"""One recurrent action-and-hold network for clean and post-reset Push-T."""

from collections import deque

import numpy as np
import torch
from torch import nn

from finish_head import eligible, finish_features, finish_head, proposed_chunks
from mixture import ActionMixture, MODES, SCALE, StopNet, inputs, rotate
from prepare_data import HORIZON
from rescue_head import AGES, BUDGET, RescueState, rescue_head


def recovery_gate(age, opening_steps):
    """Use full correction early and fade it over the second half."""
    return np.clip(2. * (1. - np.asarray(age) / opening_steps), 0., 1.)


class UnifiedGRU(ActionMixture):
    def __init__(self, width=192, keep_mode=False, finish=False, rescue=False):
        super().__init__(width, "gru_mixture")
        self.goal = StopNet()
        self.finish = finish_head(width) if finish else None
        self.rescue = rescue_head() if rescue else None
        self.keep_mode = keep_mode
        self.goal_to_action = nn.Linear(1, width, bias=False)
        self.recovery = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, width))
        self.recovery_time = nn.Linear(2, width, bias=False)
        nn.init.zeros_(self.goal_to_action.weight)
        nn.init.zeros_(self.recovery[-1].weight)
        nn.init.zeros_(self.recovery[-1].bias)
        nn.init.zeros_(self.recovery_time.weight)

    def forward(self, obs, goal, context, *, include_hidden=False):
        encoded, _ = self.sequence(obs)
        state = torch.cat((encoded[:, -1], obs[:, -1]), dim=1)
        hold = self.goal(goal)
        clean = self.trunk(self.input(state) + self.goal_to_action(hold.detach()[:, None]))
        hidden = clean + context[:, :1] * (self.recovery(clean) + self.recovery_time(context[:, 1:]))
        paths = self.anchors[None] + self.offsets(hidden).reshape(-1, MODES, HORIZON, 2)
        result = (paths, self.logits(clean if self.keep_mode else hidden), .95 + hold / 20)
        return (*result, clean) if include_hidden else result


class UnifiedPolicy:
    def __init__(self, checkpoint, execute=2):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload["config"]["architecture"] != "unified_gru":
            raise ValueError("Expected a unified GRU checkpoint.")
        config = payload["config"]
        self.opening_steps = config.get("opening_steps")
        self.max_recovery_budget = config.get("max_recovery_budget")
        self.finish_margin = config.get("finish_margin")
        self.finish_cooldown = config.get("finish_cooldown", 0)
        self.finish_stall = config.get("finish_stall", False)
        self.rescue_margin = config.get("rescue_margin")
        if self.rescue_margin is not None and (self.finish_margin is not None or execute != 2 or not self.opening_steps):
            raise ValueError("A learned retry requires two-step chunks and the short-budget recovery weights.")
        if self.finish_margin is not None and execute != 2:
            raise ValueError("The learned finishing actions use two-step chunks.")
        self.model = UnifiedGRU(config["width"], config.get("keep_mode", False),
                                finish=self.finish_margin is not None, rescue=self.rescue_margin is not None).eval()
        self.model.load_state_dict(payload["model"])
        self.execute = execute
        self.pending = deque()

    def reset(self, seed):
        self.pending.clear()
        self.stopped_target = self.previous = None
        self.age = 0
        self.budget = 300
        self.finish_next_age = 0
        self.finish_overlaps = deque(maxlen=16)
        self.rescue = RescueState()

    def set_budget(self, budget):
        self.budget = budget

    def predict(self, pose, retry_age=None):
        previous = pose if self.previous is None else self.previous
        within_budget = self.max_recovery_budget is None or self.budget <= self.max_recovery_budget
        gate = float(self.budget != 300 and within_budget)
        if gate and self.opening_steps:
            gate = float(recovery_gate(self.age, self.opening_steps))
        phase_age = self.age
        if retry_age is not None:
            phase_age = retry_age
            gate = float(recovery_gate(phase_age, self.opening_steps))
        situation = np.array([[gate, max(0, self.budget - self.age) / 150., min(phase_age, 40) / 40.]],
                             dtype=np.float32)
        obs = torch.from_numpy(inputs(np.stack((previous, pose))[None]))
        goal = torch.from_numpy(StopNet.pose_features(pose[None, 2:]))
        paths, logits, overlap, hidden = self.model(obs, goal, torch.from_numpy(situation), include_hidden=True)
        return paths[0], logits[0], overlap[0], hidden[0], obs[0]

    def finish_allowed(self, overlap):
        if not self.finish_stall:
            return True
        history = self.finish_overlaps
        return overlap < .90 and len(history) == history.maxlen and max(history) - min(history) <= .02

    @torch.inference_mode()
    def action(self, env, pose):
        age = self.age
        retry_age = self.rescue.elapsed(age, 1)
        paths, logits, overlap, hidden, obs = self.predict(pose, retry_age)
        predicted_overlap = float(overlap)
        if self.rescue_margin is not None and self.budget == BUDGET and self.rescue.started is None:
            self.rescue.observe(predicted_overlap)
            if age in AGES and predicted_overlap < .90 and not self.pending:
                self.rescue.choose(self.model.rescue, obs, age, self.rescue_margin)
                if self.rescue.mode == 1:
                    paths, logits, overlap, hidden, obs = self.predict(pose, 0)
        self.previous = pose
        self.age += 1
        if self.finish_stall and self.budget == 150:
            self.finish_overlaps.append(predicted_overlap)
        if predicted_overlap >= .963:
            if self.stopped_target is None:
                self.stopped_target = pose[:2].copy()
            self.pending.clear()
            return self.stopped_target
        self.stopped_target = None
        if not self.pending:
            chunk = paths[logits.argmax(), :self.execute]
            if (self.finish_margin is not None and age >= self.finish_next_age
                    and eligible(self.budget, age, predicted_overlap) and self.finish_allowed(predicted_overlap)):
                chunks = proposed_chunks(paths, logits)
                features = finish_features(hidden, obs, overlap, chunks, age)
                gains = self.model.finish(features)
                choice = int(gains.argmax())
                if gains[choice] > self.finish_margin:
                    chunk = chunks[choice + 1]
                    self.finish_next_age = age + self.finish_cooldown
            actions = rotate(chunk.numpy() / SCALE, pose[4]) + pose[:2]
            self.pending.extend(np.clip(actions, -.223, .223))
        target = self.pending.popleft()
        if self.rescue.elapsed(age, 2) is not None and predicted_overlap < .90:
            target = np.clip(pose[:2] + 1.25 * (target - pose[:2]), -.223, .223)
        return target
