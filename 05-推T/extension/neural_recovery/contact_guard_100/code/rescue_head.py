"""One learned retry after a difficult 150-step reset, supervised by terminal outcomes."""

from collections import deque

import torch
from torch import nn

BUDGET = 150
AGES = (64, 96)
MODES = (0, 1, 2)
RETRY_STEPS = 24
HISTORY = 16
FEATURES = 21


def rescue_head():
    return nn.Sequential(nn.Linear(FEATURES, 32), nn.SiLU(), nn.Dropout(.12),
                         nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, len(MODES) * 3))


class RescueState:
    def __init__(self):
        self.coverage = deque(maxlen=HISTORY)
        self.peak = 0.
        self.mode = 0
        self.started = None

    def observe(self, overlap):
        overlap = min(1., max(0., overlap))
        self.coverage.append(overlap)
        self.peak = max(self.peak, overlap)

    def features(self, obs, age):
        current = self.coverage[-1]
        return torch.cat((obs[-1], obs.new_tensor([
            current, self.peak, current - self.coverage[0], max(self.coverage) - min(self.coverage),
            sum(self.coverage) / len(self.coverage), age / BUDGET,
        ])))

    def elapsed(self, age, mode):
        if self.mode == mode and self.started is not None and age < self.started + RETRY_STEPS:
            return age - self.started
        return None

    def choose(self, head, obs, age, margin):
        outcomes = head(self.features(obs, age)).reshape(len(MODES), 3)
        success = outcomes[:, :2].sigmoid()
        utility = success @ outcomes.new_tensor([.35, .45]) + .20 * outcomes[:, 2].sigmoid()
        choice = int(utility.argmax())
        if choice and float(success[0, 1]) < .50 and float(utility[choice] - utility[0]) > margin:
            self.mode = choice
            self.started = age

