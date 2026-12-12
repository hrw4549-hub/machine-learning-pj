"""ACT++: Multi-frame 6x6 Spatial ResNet18 + 4-layer CVAE/Decoder ACT with Residual Delta Prediction & EMA."""
from __future__ import annotations

from collections import deque
import copy
import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sinusoidal_1d(length: int, dim: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def sinusoidal_2d(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
    assert dim % 4 == 0
    half = dim // 2
    y_pe = sinusoidal_1d(h, half, device)  # (h, half)
    x_pe = sinusoidal_1d(w, half, device)  # (w, half)
    grid_y = y_pe[:, None, :].expand(h, w, half)
    grid_x = x_pe[None, :, :].expand(h, w, half)
    return torch.cat([grid_y, grid_x], dim=-1).reshape(h * w, dim)


def replace_bn_with_gn(module: nn.Module, channels_per_group: int = 16) -> nn.Module:
    """Replace BatchNorm2d with GroupNorm for rock-solid EMA stability."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            c = child.num_features
            g = max(1, c // channels_per_group)
            while c % g != 0:
                g -= 1
            gn = nn.GroupNorm(num_groups=g, num_channels=c, affine=True)
            with torch.no_grad():
                if child.affine:
                    gn.weight.copy_(child.weight)
                    gn.bias.copy_(child.bias)
            setattr(module, name, gn)
        else:
            replace_bn_with_gn(child, channels_per_group=channels_per_group)
    return module


class SpatialResNet18(nn.Module):
    """ResNet18 backbone with stride-1 stage4 so 96x96 images yield a crisp 6x6 feature map."""

    def __init__(self, out_dim: int = 256, pretrained: bool = True, use_groupnorm: bool = False) -> None:
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = torchvision.models.resnet18(weights=weights)
        # Keep 6x6 spatial grid instead of 3x3 for fine T-block & pusher localization
        backbone.layer4[0].conv1.stride = (1, 1)
        backbone.layer4[0].downsample[0].stride = (1, 1)
        if use_groupnorm:
            replace_bn_with_gn(backbone, channels_per_group=16)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.proj = nn.Conv2d(512, out_dim, kernel_size=1)

    def forward(self, images_01: torch.Tensor) -> torch.Tensor:
        # images_01: (N, 3, 96, 96) in [0, 1]
        mean = images_01.new_tensor(IMAGENET_MEAN)[None, :, None, None]
        std = images_01.new_tensor(IMAGENET_STD)[None, :, None, None]
        x = (images_01 - mean) / std
        feat = self.proj(self.stem(x))  # (N, D, 6, 6)
        return feat


class ACTPlus(nn.Module):
    """Enhanced Action Chunking Transformer predicting residual action deltas."""

    def __init__(
        self,
        obs_horizon: int = 2,
        chunk_size: int = 16,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        num_cvae_layers: int = 4,
        dim_feedforward: int = 1024,
        latent_dim: int = 32,
        dropout: float = 0.1,
        pretrained: bool = True,
        use_groupnorm: bool = False,
        dual_view: bool = False,
    ) -> None:
        super().__init__()
        self.obs_horizon = obs_horizon
        self.chunk_size = chunk_size
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.dual_view = bool(dual_view)

        self.vision = SpatialResNet18(out_dim=d_model, pretrained=pretrained, use_groupnorm=use_groupnorm)
        if self.dual_view:
            self.vision_crop = SpatialResNet18(out_dim=d_model, pretrained=pretrained, use_groupnorm=use_groupnorm)
            self.view_embed = nn.Parameter(torch.randn(2, d_model) * 0.02)
        self.state_proj = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.action_proj = nn.Linear(2, d_model)

        self.frame_time_embed = nn.Parameter(torch.randn(obs_horizon, d_model) * 0.02)
        self.cls_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.latent_proj = nn.Linear(latent_dim, d_model)
        self.cvae_latent_head = nn.Linear(d_model, 2 * latent_dim)
        self.query_embed = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.cvae_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_cvae_layers)

        pol_enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.policy_encoder = nn.TransformerEncoder(pol_enc_layer, num_layers=num_encoder_layers)

        pol_dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.policy_decoder = nn.TransformerDecoder(pol_dec_layer, num_layers=num_decoder_layers)
        self.decoder_norm = nn.LayerNorm(d_model)
        self.action_head = nn.Linear(d_model, 2)

    def encode_cvae(
        self,
        pos_norm: torch.Tensor,         # (B, To, 2)
        delta_norm: torch.Tensor,       # (B, K, 2)
        valid_mask: Optional[torch.Tensor] = None,  # (B, K) bool
    ):
        B = pos_norm.shape[0]
        device = pos_norm.device
        cls_tok = self.cls_embed.expand(B, -1, -1)
        state_tok = self.state_proj(pos_norm) + self.frame_time_embed[None, :, :]
        act_pe = sinusoidal_1d(self.chunk_size, self.d_model, device)[None, :, :]
        act_tok = self.action_proj(delta_norm) + act_pe

        seq = torch.cat([cls_tok, state_tok, act_tok], dim=1)  # (B, 1 + To + K, D)
        if valid_mask is not None:
            pad_prefix = torch.zeros(B, 1 + self.obs_horizon, dtype=torch.bool, device=device)
            src_key_padding_mask = torch.cat([pad_prefix, ~valid_mask], dim=1)
        else:
            src_key_padding_mask = None
        out = self.cvae_encoder(seq, src_key_padding_mask=src_key_padding_mask)
        stats = self.cvae_latent_head(out[:, 0])
        mu, logvar = stats.chunk(2, dim=-1)
        return mu, logvar

    def forward(
        self,
        images_01: torch.Tensor,        # (B, To, 3, 96, 96)
        pos_norm: torch.Tensor,         # (B, To, 2)
        delta_norm: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, To = images_01.shape[:2]
        device = images_01.device

        if delta_norm is not None:
            mu, logvar = self.encode_cvae(pos_norm, delta_norm, valid_mask)
            std = torch.exp(0.5 * logvar.clamp(-10.0, 10.0))
            z = mu + std * torch.randn_like(std)
        else:
            mu = torch.zeros(B, self.latent_dim, device=device)
            logvar = torch.zeros(B, self.latent_dim, device=device)
            z = mu

        # Visual tokens: single view (B, To*36, D) or dual view (B, To*72, D)
        if self.dual_view:
            g_feat = self.vision(images_01[:, :, :3].reshape(B * To, 3, 96, 96))
            c_feat = self.vision_crop(images_01[:, :, 3:].reshape(B * To, 3, 96, 96))
            _, D, H, W = g_feat.shape
            pe2d = sinusoidal_2d(H, W, D, device)[None, None, :, :]
            g_tok = g_feat.flatten(2).transpose(1, 2).reshape(B, To, H * W, D)
            g_tok = g_tok + pe2d + self.frame_time_embed[None, :, None, :] + self.view_embed[0].view(1, 1, 1, D)
            c_tok = c_feat.flatten(2).transpose(1, 2).reshape(B, To, H * W, D)
            c_tok = c_tok + pe2d + self.frame_time_embed[None, :, None, :] + self.view_embed[1].view(1, 1, 1, D)
            vis_tok = torch.cat([g_tok.reshape(B, To * H * W, D), c_tok.reshape(B, To * H * W, D)], dim=1)
        else:
            feat = self.vision(images_01.reshape(B * To, 3, 96, 96))
            _, D, H, W = feat.shape
            pe2d = sinusoidal_2d(H, W, D, device)[None, None, :, :]  # (1, 1, H*W, D)
            vis_tok = feat.flatten(2).transpose(1, 2).reshape(B, To, H * W, D)
            vis_tok = vis_tok + pe2d + self.frame_time_embed[None, :, None, :]
            vis_tok = vis_tok.reshape(B, To * H * W, D)

        state_tok = self.state_proj(pos_norm) + self.frame_time_embed[None, :, :]
        latent_tok = self.latent_proj(z).unsqueeze(1)  # (B, 1, D)

        memory = self.policy_encoder(torch.cat([latent_tok, state_tok, vis_tok], dim=1))
        queries = self.query_embed.expand(B, -1, -1)
        dec_out = self.decoder_norm(self.policy_decoder(queries, memory))
        pred_delta_norm = self.action_head(dec_out)
        return {"pred_delta_norm": pred_delta_norm, "mu": mu, "logvar": logvar}


def act_plus_loss(
    out: Dict[str, torch.Tensor],
    target_delta_norm: torch.Tensor,
    valid_mask: torch.Tensor,
    kl_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    pred = out["pred_delta_norm"]
    mask = valid_mask.unsqueeze(-1).float()
    l1 = ((pred - target_delta_norm).abs() * mask).sum() / (mask.sum() * pred.shape[-1]).clamp(min=1.0)
    mu, logvar = out["mu"], out["logvar"]
    kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
    total = l1 + kl_weight * kl
    return {"loss": total, "action_l1": l1, "kl": kl}


class EMAModel:
    """Exponential moving average of model weights with step warmup."""

    def __init__(self, model: nn.Module, max_decay: float = 0.995, power: float = 0.75) -> None:
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.max_decay = max_decay
        self.power = power
        self.step_count = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step_count += 1
        decay = min(self.max_decay, 1.0 - (1.0 + self.step_count) ** (-self.power))
        one_minus = 1.0 - decay
        for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.mul_(decay).add_(p.data, alpha=one_minus)
        for ema_b, b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.copy_(b)


@torch.no_grad()
def recalibrate_bn(
    model: nn.Module,
    pub_ds,
    hum_ds,
    pos_mean: torch.Tensor,
    pos_std: torch.Tensor,
    device: torch.device,
    sample_fn,
    batch_size: int = 64,
    num_batches: int = 40,
    human_fraction: float = 0.25,
    hold_ds=None,
    hold_fraction: float = 0.0,
    fine_push_ds=None,
    fine_push_fraction: float = 0.0,
    panda_rs_ds=None,
    panda_rs_fraction: float = 0.0,
) -> None:
    """Recompute exact BatchNorm running stats for EMA weights over training batches."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return
    saved_momenta = [bn.momentum for bn in bns]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
    was_training = model.training
    model.train()
    gen = torch.Generator().manual_seed(999)
    for _ in range(num_batches):
        imgs, pos_noisy, _, _, _ = sample_fn(
            pub_ds, hum_ds, batch_size, human_fraction, gen, device,
            state_noise_std=0.0, outline_aug_prob=0.0,
            hold_ds=hold_ds, hold_fraction=hold_fraction,
            fine_push_ds=fine_push_ds, fine_push_fraction=fine_push_fraction,
            panda_rs_ds=panda_rs_ds, panda_rs_fraction=panda_rs_fraction,
        )
        pos_norm = (pos_noisy - pos_mean) / pos_std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            model(imgs, pos_norm)
    for bn, mom in zip(bns, saved_momenta):
        bn.momentum = mom
    model.train(was_training)


@torch.no_grad()
def recalibrate_bn_dual_view(
    model: nn.Module,
    main_ds,
    dagger_ds,
    pos_mean: torch.Tensor,
    pos_std: torch.Tensor,
    device: torch.device,
    sample_fn,
    batch_size: int = 64,
    num_batches: int = 40,
    dagger_fraction: float = 0.0,
    high_cov_prob: float = 0.35,
    extra_ds=None,
    extra_fraction: float = 0.0,
    hold_ds=None,
    hold_fraction: float = 0.0,
) -> None:
    """Recompute exact BatchNorm running stats for EMA weights on dual-view datasets."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return
    saved_momenta = [bn.momentum for bn in bns]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
    was_training = model.training
    model.train()
    gen = torch.Generator().manual_seed(999)
    for _ in range(num_batches):
        imgs, pos_noisy, _, _ = sample_fn(
            main_ds,
            dagger_ds,
            batch_size,
            dagger_fraction,
            high_cov_prob,
            gen,
            device,
            state_noise_std=0.0,
            outline_aug_prob=0.0,
            extra_ds=extra_ds,
            extra_fraction=extra_fraction,
            hold_ds=hold_ds,
            hold_fraction=hold_fraction,
        )
        pos_norm = (pos_noisy - pos_mean) / pos_std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            model(imgs, pos_norm)
    for bn, mom in zip(bns, saved_momenta):
        bn.momentum = mom
    model.train(was_training)


class ACTPlusPolicy:
    """Closed-loop inference wrapper supporting chunking or temporal ensembling."""

    def __init__(
        self,
        model: ACTPlus,
        normalization: Dict[str, object],
        device: torch.device,
        temporal_ensemble: bool = False,
        ensemble_k: float = 0.35,
        max_window: int = 6,
        exec_steps: int = 4,
        action_mode: str = "absolute",
    ) -> None:
        self.model = model.eval()
        self.dual_view = bool(getattr(model, "dual_view", False))
        self.device = device
        self.temporal_ensemble = temporal_ensemble
        self.ensemble_k = ensemble_k
        self.max_window = max_window
        self.exec_steps = exec_steps
        self.action_mode = action_mode
        self.pos_mean = torch.tensor(normalization["position_mean"], dtype=torch.float32, device=device)
        self.pos_std = torch.tensor(normalization["position_std"], dtype=torch.float32, device=device)
        self.action_mean = torch.tensor(normalization["action_mean"], dtype=torch.float32, device=device)
        self.action_std = torch.tensor(normalization["action_std"], dtype=torch.float32, device=device)
        self.delta_mean = torch.tensor(normalization["delta_mean"], dtype=torch.float32, device=device)
        self.delta_std = torch.tensor(normalization["delta_std"], dtype=torch.float32, device=device)
        self.chunk_size = model.chunk_size
        self.reset()

    def reset(self) -> None:
        self.queue = deque()
        self.step_idx = 0
        self.history_preds: Dict[int, np.ndarray] = {}

    @torch.inference_mode()
    def _predict_chunk(self, imgs_uint8: np.ndarray, pos_xy: np.ndarray) -> np.ndarray:
        imgs_t = torch.from_numpy(imgs_uint8).to(self.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        pos_t = torch.from_numpy(pos_xy).to(self.device, dtype=torch.float32)
        pos_norm = (pos_t - self.pos_mean) / self.pos_std
        out = self.model(imgs_t.unsqueeze(0), pos_norm.unsqueeze(0))
        if self.action_mode == "absolute":
            abs_chunk = (out["pred_delta_norm"][0] * self.action_std + self.action_mean).clamp(0.0, 512.0).cpu().numpy()
        else:
            delta = out["pred_delta_norm"][0] * self.delta_std + self.delta_mean
            anchor_pos = pos_t[-1:].expand_as(delta)
            abs_chunk = (anchor_pos + delta).clamp(0.0, 512.0).cpu().numpy()
        return abs_chunk

    def act(self, imgs_uint8: np.ndarray, pos_xy: np.ndarray) -> np.ndarray:
        if not self.temporal_ensemble:
            if not self.queue:
                chunk = self._predict_chunk(imgs_uint8, pos_xy)
                self.queue.extend(chunk[:self.exec_steps])
            return np.asarray(self.queue.popleft(), dtype=np.float32)

        t = self.step_idx
        self.history_preds[t] = self._predict_chunk(imgs_uint8, pos_xy)
        # Prune expired predictions
        window = min(self.chunk_size, self.max_window)
        expired = [s for s in self.history_preds if t - s >= window]
        for s in expired:
            del self.history_preds[s]

        # Exponentially weighted average over all chunks covering current step t
        weighted = np.zeros(2, dtype=np.float64)
        total_w = 0.0
        for s, chunk in self.history_preds.items():
            age = t - s
            w = math.exp(-self.ensemble_k * age)
            weighted += w * chunk[age]
            total_w += w
        self.step_idx += 1
        return np.clip(weighted / total_w, 0.0, 512.0).astype(np.float32)
