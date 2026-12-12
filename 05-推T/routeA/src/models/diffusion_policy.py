"""Diffusion Policy (DDIM + ConditionalUnet1D + GroupNorm SpatialSoftmax ResNet18) for Push-T."""
from __future__ import annotations

from collections import deque
import math
from typing import Dict, Tuple

from diffusers.schedulers.scheduling_ddim import DDIMScheduler
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def replace_bn_with_gn(module: nn.Module, channels_per_group: int = 16) -> nn.Module:
    """Recursively replace BatchNorm2d with GroupNorm (essential for EMA + Diffusion stability)."""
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


class SpatialSoftmax(nn.Module):
    """Differentiable 2D keypoint extractor over spatial feature maps."""

    def __init__(self, height: int, width: int, num_channels: int) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.num_channels = num_channels
        pos_x, pos_y = np.meshgrid(
            np.linspace(-1.0, 1.0, width),
            np.linspace(-1.0, 1.0, height),
        )
        pos_grid = np.stack([pos_x.reshape(-1), pos_y.reshape(-1)], axis=0).astype(np.float32)  # (2, H*W)
        self.register_buffer("pos_grid", torch.from_numpy(pos_grid))

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        # feature: (N, C, H, W) -> (N, C * 2)
        N, C, H, W = feature.shape
        attn = F.softmax(feature.reshape(N, C, H * W), dim=-1)
        expected_xy = torch.einsum("nck,dk->ncd", attn, self.pos_grid)  # (N, C, 2)
        return expected_xy.reshape(N, C * 2)


class DiffusionVisionEncoder(nn.Module):
    """GroupNorm ResNet18 (6x6 stage4) + SpatialSoftmax keypoint encoder."""

    def __init__(self, keypoint_channels: int = 64, pretrained: bool = True) -> None:
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = torchvision.models.resnet18(weights=weights)
        backbone.layer4[0].conv1.stride = (1, 1)
        backbone.layer4[0].downsample[0].stride = (1, 1)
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
        self.head = nn.Conv2d(512, keypoint_channels, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax(6, 6, keypoint_channels)
        self.out_dim = keypoint_channels * 2

    def forward(self, images_01: torch.Tensor) -> torch.Tensor:
        mean = images_01.new_tensor(IMAGENET_MEAN)[None, :, None, None]
        std = images_01.new_tensor(IMAGENET_STD)[None, :, None, None]
        x = (images_01 - mean) / std
        feat = self.head(self.stem(x))
        return self.spatial_softmax(feat)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        emb = math.log(10000.0) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, n_groups: int = 8) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_ch),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        cond_dim: int,
        kernel_size: int = 5,
        n_groups: int = 8,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(in_ch, out_ch, kernel_size, n_groups=n_groups),
            Conv1dBlock(out_ch, out_ch, kernel_size, n_groups=n_groups),
        ])
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_ch * 2),
        )
        self.residual_conv = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.blocks[0](x)
        scale, bias = self.cond_encoder(cond).chunk(2, dim=-1)
        out = out * (1.0 + scale[:, :, None]) + bias[:, :, None]
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    def __init__(
        self,
        input_dim: int = 2,
        global_cond_dim: int = 260,
        diffusion_step_embed_dim: int = 256,
        down_dims: Tuple[int, ...] = (256, 512, 1024),
        kernel_size: int = 5,
        n_groups: int = 8,
    ) -> None:
        super().__init__()
        all_dims = [input_dim] + list(down_dims)
        start_dim = down_dims[0]
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_step_embed_dim),
            nn.Linear(diffusion_step_embed_dim, diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_step_embed_dim * 4, diffusion_step_embed_dim),
        )
        cond_dim = diffusion_step_embed_dim + global_cond_dim

        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        self.down_modules = nn.ModuleList()
        for idx, (d_in, d_out) in enumerate(in_out):
            is_last = idx >= len(in_out) - 1
            self.down_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(d_in, d_out, cond_dim, kernel_size, n_groups),
                ConditionalResidualBlock1D(d_out, d_out, cond_dim, kernel_size, n_groups),
                nn.Conv1d(d_out, d_out, 3, stride=2, padding=1) if not is_last else nn.Identity(),
            ]))

        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size, n_groups),
            ConditionalResidualBlock1D(mid_dim, mid_dim, cond_dim, kernel_size, n_groups),
        ])

        self.up_modules = nn.ModuleList()
        for d_in, d_out in reversed(in_out[1:]):
            self.up_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(d_out * 2, d_in, cond_dim, kernel_size, n_groups),
                ConditionalResidualBlock1D(d_in, d_in, cond_dim, kernel_size, n_groups),
                nn.ConvTranspose1d(d_in, d_in, 4, stride=2, padding=1),
            ]))

        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size, n_groups=n_groups),
            nn.Conv1d(start_dim, input_dim, 1),
        )

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        # sample: (B, T, 2) -> (B, 2, T)
        x = sample.transpose(1, 2)
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], dtype=torch.long, device=x.device)
        if timestep.ndim == 0:
            timestep = timestep[None]
        timestep = timestep.expand(x.shape[0])
        cond = torch.cat([self.diffusion_step_encoder(timestep), global_cond], dim=-1)

        h = []
        for res1, res2, downsample in self.down_modules:
            x = res1(x, cond)
            x = res2(x, cond)
            h.append(x)
            x = downsample(x)

        for mid in self.mid_modules:
            x = mid(x, cond)

        for res1, res2, upsample in self.up_modules:
            x = torch.cat([x, h.pop()], dim=1)
            x = res1(x, cond)
            x = res2(x, cond)
            x = upsample(x)

        x = self.final_conv(x)
        return x.transpose(1, 2)


class DiffusionPushTPolicy(nn.Module):
    """End-to-end Diffusion Policy with SpatialSoftmax ResNet18 + ConditionalUnet1D."""

    def __init__(
        self,
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        keypoint_channels: int = 64,
        num_train_timesteps: int = 100,
        num_inference_steps: int = 16,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.num_train_timesteps = num_train_timesteps
        self.num_inference_steps = num_inference_steps

        self.vision = DiffusionVisionEncoder(keypoint_channels=keypoint_channels, pretrained=pretrained)
        global_cond_dim = obs_horizon * (self.vision.out_dim + 2)
        self.noise_pred_net = ConditionalUnet1D(
            input_dim=2,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=256,
            down_dims=(256, 512, 1024),
            kernel_size=5,
            n_groups=8,
        )
        self.scheduler = DDIMScheduler(
            num_train_timesteps=num_train_timesteps,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )
        alphas_cumprod = self.scheduler.alphas_cumprod.to(dtype=torch.float32)
        self.register_buffer("_sqrt_alpha_prod", alphas_cumprod.sqrt(), persistent=False)
        self.register_buffer("_sqrt_one_minus_alpha_prod", (1.0 - alphas_cumprod).sqrt(), persistent=False)

    @staticmethod
    def normalize_coord(x: torch.Tensor) -> torch.Tensor:
        return 2.0 * (x / 512.0) - 1.0

    @staticmethod
    def denormalize_coord(x: torch.Tensor) -> torch.Tensor:
        return ((x + 1.0) * 0.5) * 512.0

    def encode_obs(self, images_01: torch.Tensor, agent_pos: torch.Tensor) -> torch.Tensor:
        B, To = images_01.shape[:2]
        vis_feat = self.vision(images_01.reshape(B * To, 3, 96, 96)).reshape(B, To, -1)
        pos_norm = self.normalize_coord(agent_pos)
        cond = torch.cat([vis_feat, pos_norm], dim=-1).reshape(B, -1)
        return cond

    def compute_loss(self, images_01: torch.Tensor, agent_pos: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        B = images_01.shape[0]
        device = images_01.device
        cond = self.encode_obs(images_01, agent_pos)
        actions_norm = self.normalize_coord(actions)
        noise = torch.randn_like(actions_norm)
        timesteps = torch.randint(0, self.num_train_timesteps, (B,), device=device, dtype=torch.long)
        sqrt_a = self._sqrt_alpha_prod[timesteps].view(B, 1, 1)
        sqrt_om = self._sqrt_one_minus_alpha_prod[timesteps].view(B, 1, 1)
        noisy_actions = sqrt_a * actions_norm + sqrt_om * noise
        pred_noise = self.noise_pred_net(noisy_actions, timesteps, global_cond=cond)
        return F.mse_loss(pred_noise, noise)

    def forward(self, images_01: torch.Tensor, agent_pos: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.compute_loss(images_01, agent_pos, actions)

    @torch.inference_mode()
    def predict_action_chunk(
        self,
        images_01: torch.Tensor,
        agent_pos: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        B = images_01.shape[0]
        device = images_01.device
        cond = self.encode_obs(images_01, agent_pos)
        sample = torch.randn((B, self.pred_horizon, 2), device=device, dtype=torch.float32, generator=generator)
        self.scheduler.set_timesteps(self.num_inference_steps, device=device)
        for t in self.scheduler.timesteps:
            pred_noise = self.noise_pred_net(sample, t, global_cond=cond)
            sample = self.scheduler.step(pred_noise, t, sample, generator=generator).prev_sample
        return self.denormalize_coord(sample).clamp(0.0, 512.0)


class DiffusionPushTInference:
    """Closed-loop inference wrapper for DiffusionPushTPolicy."""

    def __init__(
        self,
        model: DiffusionPushTPolicy,
        device: torch.device,
        exec_steps: int = 8,
        seed: int = 0,
    ) -> None:
        self.model = model.eval()
        self.device = device
        self.exec_steps = exec_steps
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        self.queue = deque()
        self.generator = torch.Generator(device=self.device).manual_seed(self.seed)

    @torch.inference_mode()
    def act(self, imgs_uint8: np.ndarray, pos_xy: np.ndarray) -> np.ndarray:
        if not self.queue:
            imgs_t = torch.from_numpy(imgs_uint8).to(self.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            pos_t = torch.from_numpy(pos_xy).to(self.device, dtype=torch.float32)
            chunk = self.model.predict_action_chunk(
                imgs_t.unsqueeze(0), pos_t.unsqueeze(0), generator=self.generator
            )[0]
            self.queue.extend(chunk[:self.exec_steps].cpu().numpy())
        return np.asarray(self.queue.popleft(), dtype=np.float32)
