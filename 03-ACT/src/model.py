"""Dimension-safe adapter around the pinned official ACT DETRVAE implementation.

Upstream source and its MIT license live in vendor/act; no vendor file is changed.
The decoder returns its final layer, fixing upstream's selection of layer zero.
"""
from pathlib import Path
import sys

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

_VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "act"
for _path in (_VENDOR, _VENDOR / "detr"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from detr.models.backbone import BackboneBase, FrozenBatchNorm2d, Joiner
from detr.models.detr_vae import DETRVAE
from detr.models.position_encoding import PositionEmbeddingSine
from detr.models.transformer import Transformer, TransformerEncoder, TransformerEncoderLayer


class ACTModel(nn.Module):
    """Images are RGB float [0,1], shaped [B,cameras,3,H,W].

    State and target actions must already use train-only standardization. Actions
    and is_pad are provided together for posterior training; omit both for z=0.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = dict(config)
        dim = int(config.get("hidden_dim", 128))
        nheads = int(config.get("nheads", 4))
        if dim % nheads or dim % 4:
            raise ValueError("hidden_dim must be divisible by nheads and 4")
        self.state_dim = int(config["state_dim"])
        self.action_dim = int(config["action_dim"])
        self.chunk_size = int(config.get("chunk_size", 20))
        self.camera_names = list(config["camera_names"])
        if min(self.state_dim, self.action_dim, self.chunk_size) < 1 or not self.camera_names:
            raise ValueError("state/action/chunk dimensions and camera list must be nonempty")
        if config.get("backbone", "resnet18") != "resnet18":
            raise ValueError("This pinned adapter supports resnet18 only")
        weights = ResNet18_Weights.IMAGENET1K_V1 if config.get("pretrained_backbone", False) else None
        cnn = resnet18(weights=weights, norm_layer=FrozenBatchNorm2d)
        backbone = Joiner(BackboneBase(cnn, True, 512, False),
                          PositionEmbeddingSine(dim // 2, normalize=True))
        backbone.num_channels = 512
        enc_layers = int(config.get("enc_layers", 2))
        dec_layers = int(config.get("dec_layers", 2))
        if min(enc_layers, dec_layers) < 1:
            raise ValueError("Encoder and decoder must each have at least one layer")
        dropout = float(config.get("dropout", 0.1))
        feedforward = int(config.get("dim_feedforward", 512))
        transformer = Transformer(
            d_model=dim, nhead=nheads, num_encoder_layers=enc_layers,
            num_decoder_layers=dec_layers, dim_feedforward=feedforward,
            dropout=dropout, normalize_before=False, return_intermediate_dec=False,
        )
        posterior_encoder = TransformerEncoder(
            TransformerEncoderLayer(dim, nheads, feedforward, dropout, "relu", False),
            enc_layers,
        )
        self.model = DETRVAE([backbone], transformer, posterior_encoder,
                             self.action_dim, self.chunk_size, self.camera_names)
        # ALOHA's 14-dimensional input assumptions are independent of action size.
        self.model.input_proj_robot_state = nn.Linear(self.state_dim, dim)
        self.model.encoder_joint_proj = nn.Linear(self.state_dim, dim)
        self.model.encoder_action_proj = nn.Linear(self.action_dim, dim)
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))

    def forward(self, state, images, actions=None, is_pad=None):
        if state.ndim != 2 or state.shape[-1] != self.state_dim:
            raise ValueError(f"Expected state [B,{self.state_dim}]")
        if (images.ndim != 5 or images.shape[:3] != (state.shape[0], len(self.camera_names), 3)
                or not images.is_floating_point()):
            raise ValueError("Expected RGB float images [B,num_cameras,3,H,W]")
        if actions is not None:
            if actions.shape != (state.shape[0], self.chunk_size, self.action_dim):
                raise ValueError("Target actions must have shape [B,chunk_size,action_dim]")
            if is_pad is None or is_pad.shape != actions.shape[:2] or is_pad.dtype != torch.bool:
                raise ValueError("is_pad must be bool [B,chunk_size] when actions are supplied")
        elif is_pad is not None:
            raise ValueError("is_pad has no meaning without target actions")
        normalized_images = (images - self.image_mean) / self.image_std
        predictions, _, (mu, logvar) = self.model(state, normalized_images, None, actions, is_pad)
        return {"pred_actions": predictions, "mu": mu, "logvar": logvar}
