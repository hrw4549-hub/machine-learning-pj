"""Learn when a millimeter-scale push edit or a pause improves the settled result."""
from collections import deque

import numpy as np
import torch
from torch import nn

from evaluate_clean_stability import digest
from evaluate_ensemble_stability import CHECKPOINTS
from mixture import SCALE, inputs, rotate
from recovery_blend import PROFILES, RecoveryBlend, head, predicted_overlap

OPENER = "directional/step_007000.pt"
BLEND = "blend/head.pt"
MODES = ("keep", "shorten", "extend", "pause")
EDIT_STEPS = 6
PAUSE_STEPS = 10
FEATURES = 25
MARGINS = (.04, .10)


class PrecisionValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(FEATURES, 48), nn.LayerNorm(48), nn.SiLU(),
                                     nn.Dropout(.10), nn.Linear(48, 32), nn.SiLU(),
                                     nn.Linear(32, len(MODES) * 3))

    def forward(self, value):
        return self.network(value).reshape(-1, len(MODES), 3)


def provenance(runs):
    hashes = {name: digest(runs / name) for name in CHECKPOINTS}
    if hashes != CHECKPOINTS:
        raise ValueError("Mismatched ensemble checkpoints.")
    hashes.update({name: digest(runs / name) for name in (BLEND, OPENER)})
    return hashes


def make_blend(runs, budget):
    payload = torch.load(runs / BLEND, map_location="cpu", weights_only=True)
    if payload["models_sha256"] != CHECKPOINTS:
        raise ValueError("Mismatched blending experts.")
    network = head().eval()
    network.load_state_dict(payload["model"])
    return RecoveryBlend(runs, network, PROFILES["margin06"], budget)


def utility(output):
    return output.sigmoid() @ output.new_tensor([.40, .45, .15])


class PrecisionRecovery:
    def __init__(self, blend, model=None, margin=.04):
        self.blend = blend
        self.model = model
        self.margin = margin

    def reset(self, seed):
        self.blend.reset(seed)
        self.past = None
        self.observations = deque(maxlen=8)
        self.decision = None
        self.mode = 0
        self.hold = None

    @property
    def stopped_target(self):
        return self.blend.stopped_target if self.hold is None else self.hold

    def prepare(self, env, pose):
        elapsed = self.blend.age
        guess = predicted_overlap(self.blend.base, pose)
        start_chunk = not self.blend.base.pending
        command = self.blend.action(env, pose)
        remaining = self.blend.budget - elapsed
        past = pose if self.past is None else self.past
        self.past = pose
        self.observations.append(guess)
        local = SCALE * rotate(command - pose[:2], -pose[4])
        distance = float(np.linalg.norm(local) / SCALE)
        can_edit = (self.decision is None and start_chunk and 10 <= elapsed and remaining >= 16
                    and .83 <= guess < .962 and distance >= .005)
        vector = None
        if can_edit:
            vector = np.concatenate((inputs(np.stack((past, pose)))[-1],
                                     [*local, distance * SCALE, guess, guess - self.observations[0],
                                      max(self.observations), elapsed / 150, remaining / 150,
                                      self.blend.budget / 150, float(self.blend.mode != 0)])).astype(np.float32)
        return command, vector, guess, elapsed

    def set_edit(self, pose, guess, age, mode):
        self.decision = age
        self.mode = mode
        self.hold = pose[:2].copy() if mode == 3 else None
        # The demonstrated planner uses smaller edits near the target.
        self.offset = .002 if guess >= .90 else .004

    def execute(self, pose, command, guess, age):
        if self.decision is None or not self.mode:
            return command
        elapsed = age - self.decision
        if self.hold is not None:
            if elapsed < PAUSE_STEPS:
                return self.hold
            self.hold = None
            self.blend.base.pending.clear()
        if self.mode in (1, 2) and elapsed < EDIT_STEPS and guess < .963:
            delta = command - pose[:2]
            length = float(np.linalg.norm(delta))
            if length >= .004:
                direction = -1 if self.mode == 1 else 1
                offset = direction * min(self.offset, length / 2)
                return np.clip(command + offset * delta / length, -.223, .223)
        return command

    @torch.inference_mode()
    def action(self, env, pose):
        command, vector, guess, elapsed = self.prepare(env, pose)
        if vector is not None and self.model is not None:
            raw = self.model(torch.from_numpy(vector[None]))[0]
            values = utility(raw)
            choice = int(values.argmax())
            # Preserve the original route when the critic expects it to reach high precision.
            if (values[choice] - values[0] <= self.margin or raw[0, 1].sigmoid() >= .75
                    or raw[choice, 0].sigmoid() + .05 < raw[0, 0].sigmoid()):
                choice = 0
            self.set_edit(pose, guess, elapsed, choice)
        return self.execute(pose, command, guess, elapsed)

