"""Optional, deterministic training controls; baseline defaults are unchanged."""
import math

import torch
import torch.nn.functional as F


def validate_resume_config(saved, current):
    """Reject both changed and removed behavioral settings on resume."""
    ignored = {"steps", "eval_every", "dataset", "split_dir"}
    missing = object()
    for key in (saved.keys() | current.keys()) - ignored:
        if saved.get(key, missing) != current.get(key, missing):
            raise ValueError(f"Resume config mismatch: {key}")


def augment_images(images, shift_pixels=0):
    """Independent integer translations per image; replicate padding, no label change.

    Uses torch's device RNG, which is included in the training checkpoint.
    Applied only during training, before ImageNet normalization.
    """
    pad = int(shift_pixels)
    if pad == 0:
        return images
    if not 0 < pad <= 16:
        raise ValueError("image_shift_pixels must be in [0,16]")
    batch, cameras, channels, height, width = images.shape
    flat = images.reshape(batch * cameras, channels, height, width)
    padded = F.pad(flat, (pad, pad, pad, pad), mode="replicate")
    shifts = torch.randint(2 * pad + 1, (len(flat), 2), device=images.device)
    row = torch.arange(height, device=images.device)[None, :, None] + shifts[:, 0, None, None]
    col = torch.arange(width, device=images.device)[None, None, :] + shifts[:, 1, None, None]
    result = padded.permute(0, 2, 3, 1)[torch.arange(len(flat), device=images.device)[:, None, None], row, col]
    return result.permute(0, 3, 1, 2).reshape_as(images)


def learning_rate_factor(step, config):
    schedule = config.get("lr_schedule", "constant")
    if schedule == "constant":
        return 1.0
    if schedule != "cosine":
        raise ValueError(f"Unsupported lr_schedule: {schedule}")
    total = int(config["schedule_steps"])
    warmup = int(config.get("warmup_steps", 0))
    floor = float(config.get("min_lr_ratio", .1))
    if not 0 <= warmup < total or not 0 <= floor <= 1:
        raise ValueError("Invalid cosine schedule bounds")
    if step <= warmup:
        return step / max(1, warmup)
    progress = min(1., max(0., (step - warmup) / (total - warmup)))
    return floor + (1 - floor) * .5 * (1 + math.cos(math.pi * progress))
