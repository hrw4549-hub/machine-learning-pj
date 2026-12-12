"""Attention and conditional flow policies for anchored Push-T action chunks."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from classic import CLASSIC_ARCHITECTURES, ClassicMixture
from mixture import ActionMixture, MODES, Residual, assign_modes
from prepare_data import HORIZON

ARCHITECTURES = ("mlp_mixture", "gru_mixture", "attention_mixture", "flow_mixture", *CLASSIC_ARCHITECTURES)


class AttentionMixture(nn.Module):
    """Each action prototype attends to the two observations before predicting a residual."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("anchors", torch.zeros(MODES, HORIZON, 2))
        self.observation = nn.Linear(15, width)
        self.frame_position = nn.Parameter(torch.zeros(1, 2, width))
        self.prototype = nn.Linear(2 * HORIZON, width)
        self.mode_embedding = nn.Parameter(torch.randn(1, MODES, width) * .02)
        layer = nn.TransformerDecoderLayer(
            width, 4, dim_feedforward=2 * width, dropout=.05,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=2, norm=nn.LayerNorm(width))
        self.logit = nn.Linear(width, 1)
        self.offset = nn.Linear(width, 2 * HORIZON)

    def forward(self, states):
        observations = self.observation(states) + self.frame_position
        prototypes = self.prototype(self.anchors.flatten(1))[None] + self.mode_embedding
        tokens = self.decoder(prototypes.expand(len(states), -1, -1), observations)
        residual = self.offset(tokens).reshape(-1, MODES, HORIZON, 2)
        return self.anchors[None] + residual, self.logit(tokens).squeeze(-1)


class FlowMixture(nn.Module):
    """Learn a conditional velocity field from noisy action anchors to demonstrations."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("anchors", torch.zeros(MODES, HORIZON, 2))
        self.context = nn.Sequential(nn.Linear(30, width), Residual(width), Residual(width), nn.LayerNorm(width))
        self.logits = nn.Linear(width, MODES)
        self.mode_embedding = nn.Embedding(MODES, 32)
        self.velocity = nn.Sequential(
            nn.Linear(width + 32 + 2 * HORIZON + 3, width),
            Residual(width), Residual(width), nn.LayerNorm(width), nn.Linear(width, 2 * HORIZON),
        )

    def vector_field(self, context, modes, commands, time):
        phase = torch.cat((time, torch.sin(math.pi * time), torch.cos(math.pi * time)), dim=-1)
        state = torch.cat((context, self.mode_embedding(modes), commands.flatten(-2), phase), dim=-1)
        return self.velocity(state).reshape_as(commands)

    def training_loss(self, states, actions, valid):
        context = self.context(states.flatten(1))
        mode, weight = assign_modes(self.anchors, actions, valid)
        noise = .18 * torch.randn_like(actions)
        noise *= torch.rand((len(states), 1, 1), device=states.device) > .25
        start = self.anchors[mode] + noise
        velocity = (actions - start) * valid[..., None]
        time = torch.rand((len(states), 1), device=states.device)
        point = start + time[..., None] * velocity
        predicted = self.vector_field(context, mode, point, time)
        error = F.smooth_l1_loss(predicted, velocity, beta=.10, reduction="none").mean(-1)
        return (error * weight).sum() / weight.sum() + .22 * F.cross_entropy(self.logits(context), mode)

    def forward(self, states):
        context = self.context(states.flatten(1))
        batch = len(states)
        mode = torch.arange(MODES, device=states.device).expand(batch, -1)
        commands = self.anchors.expand(batch, -1, -1, -1)
        conditioned = context[:, None].expand(-1, MODES, -1)
        for step in range(4):
            time = commands.new_full((batch, MODES, 1), step / 4)
            commands = commands + self.vector_field(conditioned, mode, commands, time) / 4
        return commands, self.logits(context)


def build_model(width, architecture):
    if architecture in CLASSIC_ARCHITECTURES:
        return ClassicMixture(width, architecture)
    if architecture == "attention_mixture":
        return AttentionMixture(width)
    if architecture == "flow_mixture":
        return FlowMixture(width)
    return ActionMixture(width, architecture)
