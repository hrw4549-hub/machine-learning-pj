"""A learned recovery-only change to MLP/GRU voting after observing initial progress."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from evaluate import Policy
from evaluate_ensemble_stability import CHECKPOINTS, resolve_weight
from mixture import StopNet, inputs

DECISION_STEP = 20
DURATION = 32
WEIGHTS = (.5, .2, .8)
FEATURES = 21
PROFILES = {"margin025": .025, "margin06": .06}


def make_base(runs: Path):
    mlp, gru, stop = (resolve_weight(runs, name) for name in CHECKPOINTS)
    return Policy(mlp, 2, stop_checkpoint=stop, second_checkpoint=gru)


def head():
    return nn.Sequential(nn.Linear(FEATURES, 32), nn.SiLU(), nn.Dropout(.12),
                         nn.Linear(32, 20), nn.SiLU(), nn.Linear(20, len(WEIGHTS) * 3))


def predicted_overlap(policy, pose):
    estimate = policy.stop.overlap(torch.from_numpy(StopNet.pose_features(pose[2:])))
    return float(estimate.clamp(0., 1.))


def features(policy, pose, first_pose, first_overlap, overlap, budget):
    last = policy.history[-1] if policy.history else pose
    observed = inputs(np.stack((last, pose)))[-1]
    shift = 20. * (pose[2:4] - first_pose[2:4])
    angle = np.sin(pose[4] - first_pose[4])
    return np.concatenate((observed, shift, [angle, overlap, overlap - first_overlap, budget / 150])).astype(np.float32)


def eligible(policy, overlap):
    return not policy.pending and overlap < .88


def choose(values, margin):
    probabilities = values.sigmoid()
    utilities = probabilities @ values.new_tensor([.35, .45, .20])
    best, mode = utilities.max(dim=-1)
    condition = (best - utilities[..., 0] > margin) & (probabilities[..., 0, 1] < .60)
    return torch.where(condition, mode, 0)


class RecoveryBlend:
    def __init__(self, runs, network, margin, budget):
        self.base = make_base(runs)
        self.network = network
        self.margin = margin
        self.budget = budget

    @property
    def stopped_target(self):
        return self.base.stopped_target

    def reset(self, seed):
        self.base.reset(seed)
        self.age = 0
        self.mode = 0
        self.first_pose = self.first_overlap = None

    @torch.inference_mode()
    def action(self, env, pose):
        if self.age == 0:
            self.first_pose = pose.copy()
            self.first_overlap = predicted_overlap(self.base, pose)
        if self.age == DECISION_STEP:
            overlap = predicted_overlap(self.base, pose)
            if eligible(self.base, overlap):
                vector = features(self.base, pose, self.first_pose, self.first_overlap, overlap, self.budget)
                scores = self.network(torch.from_numpy(vector)).reshape(len(WEIGHTS), 3)
                self.mode = int(choose(scores, self.margin))
        weight = .5
        if self.mode and DECISION_STEP <= self.age < DECISION_STEP + DURATION:
            if predicted_overlap(self.base, pose) < .90:
                weight = WEIGHTS[self.mode]
        self.age += 1
        return self.base.action(env, pose, gru_weight=weight)

