"""Predict the local benefit of alternate finishing actions."""

import torch
from torch import nn

MIN_COVERAGE = .74
FIRST_STEP = 24
LOOKAHEAD = 12


def eligible(budget, age, coverage):
    return budget == 150 and FIRST_STEP <= age <= budget - LOOKAHEAD and MIN_COVERAGE <= coverage < .963


def proposed_chunks(paths, logits):
    ids = logits.argsort(descending=True, stable=True)[:3]
    best, second, third = paths[ids, :2]
    return torch.stack((best, best * .55, second, third))


def finish_features(hidden, obs, overlap, chunks, age):
    timing = hidden.new_tensor([age / 150.])
    return torch.cat((hidden, obs[-1], overlap.reshape(1), chunks.flatten(), timing))


def finish_head(width):
    return nn.Sequential(nn.LayerNorm(width + 33), nn.Linear(width + 33, 64), nn.SiLU(),
                         nn.Dropout(.15), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3))
