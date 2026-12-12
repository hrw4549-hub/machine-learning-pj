"""Standard temporal encoders feeding a shared action-mixture head."""
import torch
from torch import nn
from torch.nn import functional as F

from mixture import MODES, Residual
from prepare_data import HORIZON

CLASSIC_ARCHITECTURES = ("transformer_mixture", "lstm_mixture", "tcn_mixture", "history_mlp")
HISTORY = 8


class CausalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.padding = 2 * dilation
        self.conv = nn.Conv1d(width, width, kernel_size=3, dilation=dilation)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, width)

    def forward(self, sequence):
        padded = F.pad(self.norm(sequence).transpose(1, 2), (self.padding, 0))
        hidden = self.conv(padded).transpose(1, 2)
        return sequence + self.out(F.gelu(hidden))


class ClassicMixture(nn.Module):
    def __init__(self, width, architecture):
        super().__init__()
        self.architecture = architecture
        self.register_buffer("anchors", torch.zeros(MODES, HORIZON, 2))
        if architecture == "history_mlp":
            self.encoder = nn.Sequential(nn.Flatten(1), nn.Linear(HISTORY * 15, width),
                                         Residual(width), Residual(width))
        else:
            self.project = nn.Linear(15, width)
            if architecture == "transformer_mixture":
                self.position = nn.Parameter(torch.randn(1, HISTORY, width) * .02)
                block = nn.TransformerEncoderLayer(
                    width, 4, dim_feedforward=2 * width, dropout=.05,
                    activation="gelu", batch_first=True, norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(block, num_layers=3, enable_nested_tensor=False)
            elif architecture == "lstm_mixture":
                self.encoder = nn.LSTM(width, width, num_layers=2, batch_first=True, dropout=.05)
            elif architecture == "tcn_mixture":
                self.encoder = nn.Sequential(*(CausalBlock(width, dilation) for dilation in (1, 2, 4)))
            else:
                raise ValueError(f"Unknown temporal encoder: {architecture}")
        self.trunk = nn.Sequential(nn.Linear(width + 15, width), Residual(width), nn.LayerNorm(width))
        self.logits = nn.Linear(width, MODES)
        self.offsets = nn.Linear(width, MODES * HORIZON * 2)

    def forward(self, states):
        if self.architecture == "history_mlp":
            encoded = self.encoder(states)
        else:
            observations = self.project(states)
            if self.architecture == "transformer_mixture":
                observations = observations + self.position
            sequence = self.encoder(observations)
            if self.architecture == "lstm_mixture":
                sequence = sequence[0]
            encoded = sequence[:, -1]
        context = self.trunk(torch.cat((encoded, states[:, -1]), dim=-1))
        shifts = self.offsets(context).reshape(-1, MODES, HORIZON, 2)
        return self.anchors[None] + shifts, self.logits(context)
