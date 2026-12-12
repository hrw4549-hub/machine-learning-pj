"""Neural action mixtures in the T-block coordinate frame."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare_data import HORIZON, features

SCALE = 20.
MODES = 24


def rotate(vectors, angles):
    cosine = np.cos(angles)
    sine = np.sin(angles)
    x, y = vectors[..., 0], vectors[..., 1]
    return np.stack((cosine * x - sine * y, sine * x + cosine * y), axis=-1)


def inputs(poses):
    pose = poses[..., -1, :]
    delta = poses[..., 1:, :] - poses[..., :-1, :]
    displacement = rotate(delta[..., :2], -pose[..., None, 4])
    block_motion = rotate(delta[..., 2:4], -pose[..., None, 4])
    angular = np.sin(delta[..., 4:5])
    velocity = np.concatenate((SCALE * displacement, SCALE * block_motion, angular), axis=-1)
    velocity = np.concatenate((np.zeros_like(velocity[..., :1, :]), velocity), axis=-2)
    return np.concatenate((features(poses), velocity), axis=-1).astype(np.float32)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                   nn.SiLU(), nn.Linear(width * 2, width))

    def forward(self, state):
        return state + self.layer(state)


class ActionMixture(nn.Module):
    def __init__(self, width=192, architecture="mlp_mixture"):
        super().__init__()
        self.architecture = architecture
        self.register_buffer("anchors", torch.zeros(MODES, HORIZON, 2))
        if architecture == "gru_mixture":
            self.sequence = nn.GRU(15, width, num_layers=2, batch_first=True)
            self.input = nn.Linear(15 + width, width)
        elif architecture == "mlp_mixture":
            self.input = nn.Linear(30, width)
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        self.trunk = nn.Sequential(Residual(width), Residual(width), Residual(width), nn.LayerNorm(width))
        self.logits = nn.Linear(width, MODES)
        self.offsets = nn.Linear(width, MODES * HORIZON * 2)

    def forward(self, states):
        if self.architecture == "gru_mixture":
            sequence, _ = self.sequence(states)
            state = torch.cat((sequence[:, -1], states[:, -1]), dim=1)
        else:
            state = states.flatten(1)
        context = self.trunk(self.input(state))
        shifts = self.offsets(context).reshape(-1, MODES, HORIZON, 2)
        return self.anchors[None] + shifts, self.logits(context)


class StopNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                                    nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    @staticmethod
    def pose_features(pose):
        yaw_error = pose[..., 2] + np.pi / 4
        return np.stack((50 * pose[..., 0], 50 * pose[..., 1], np.sin(yaw_error),
                         np.cos(yaw_error) - 1), axis=-1).astype(np.float32)

    def forward(self, values):
        return self.layers(values).squeeze(-1)

    def overlap(self, values):
        return .95 + self(values) / 20


def mixture_loss(model, obs, actions, valid):
    proposals, logits = model(obs)
    assigned, weight = assign_modes(model.anchors, actions, valid)
    chosen = proposals[torch.arange(len(obs), device=obs.device), assigned]
    error = F.smooth_l1_loss(chosen, actions, beta=.10, reduction="none").mean(-1)
    return (error * weight).sum() / weight.sum() + .22 * F.cross_entropy(logits, assigned)


def assign_modes(anchors, actions, valid):
    weight = valid * torch.linspace(2., .5, HORIZON, device=actions.device)
    distance = ((anchors[None] - actions[:, None]).square().sum(-1) * weight[:, None]).sum(-1)
    return distance.argmin(1), weight
