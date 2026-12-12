"""Evaluate ACT z=0 regression on a frozen valid/test split, without simulation.

Example: python scripts/evaluate_offline.py --checkpoint runs/lift20/best.pt
         --split valid --output runs/lift20/offline_valid

Raw metrics are in original OSC_POSE control-input units, before clipping or the
controller's physical scaling. They are comparable across train_20/train_50;
normalized metrics use each checkpoint's own training-set statistics.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import LiftDataset, read_split
from src.model import ACTModel


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
                          encoding="utf-8")


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def batch_error_totals(prediction, target, is_pad, action_std):
    """Return additive error totals; padding never changes the denominator.

    For each dimension, |(pred*std+mean)-(target*std+mean)| equals
    |pred-target|*std. This avoids subtracting two nearly equal de-normalized
    values while giving the original control-input error exactly algebraically.
    """
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[-1] != 7:
        raise ValueError("prediction and target must both be [B,K,7]")
    if is_pad.shape != prediction.shape[:2] or is_pad.dtype != torch.bool:
        raise ValueError("is_pad must be bool [B,K]")
    std = torch.as_tensor(action_std, dtype=torch.float32, device=prediction.device)
    if std.shape != (7,) or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("action_std must contain seven positive finite values")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise FloatingPointError("Nonfinite prediction or target")
    valid = ~is_pad
    error = (prediction.float() - target.float()).abs()
    raw_error = error * std
    valid_elements = valid.unsqueeze(-1).expand_as(error)
    first_valid = valid[:, 0]
    return {
        "normalized_sum": error.masked_select(valid_elements).sum(dtype=torch.float64).item(),
        "raw_sum": raw_error.masked_select(valid_elements).sum(dtype=torch.float64).item(),
        "valid_action_elements": int(valid_elements.sum().item()),
        "first_raw_sum_per_dim": raw_error[:, 0][first_valid].sum(dim=0, dtype=torch.float64).cpu().numpy(),
        "valid_first_actions": int(first_valid.sum().item()),
    }


@torch.inference_mode()
def evaluate(model, dataset, stats, batch_size, device):
    model.eval()
    normalized_sum = raw_sum = 0.0
    elements = first_count = 0
    first_sum = np.zeros(7, dtype=np.float64)
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
        batch = {key: value.to(device) for key, value in batch.items()}
        # Neither target actions nor padding enter the model: deployed ACT prior z=0.
        prediction = model(batch["state"], batch["images"])["pred_actions"]
        totals = batch_error_totals(prediction, batch["actions"], batch["is_pad"], stats["action_std"])
        normalized_sum += totals["normalized_sum"]
        raw_sum += totals["raw_sum"]
        elements += totals["valid_action_elements"]
        first_sum += totals["first_raw_sum_per_dim"]
        first_count += totals["valid_first_actions"]
    if elements == 0 or first_count == 0:
        raise ValueError("Evaluation requires at least one valid target")
    first_mae = first_sum / first_count
    return {
        "normalized_masked_chunk_l1": normalized_sum / elements,
        "raw_masked_chunk_l1": raw_sum / elements,
        "raw_first_action_mae_per_dim": first_mae.tolist(),
        "raw_first_action_l1": float(first_mae.mean()),
        "valid_chunk_action_elements": elements,
        "valid_chunk_action_vectors": elements // 7,
        "first_action_count": first_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trusted local project checkpoint")
    parser.add_argument("--split", required=True, choices=["valid", "test"])
    parser.add_argument("--output", required=True, type=Path, help="New output directory; never overwritten")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, help="Defaults to checkpoint training batch size")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu explicitly")
    # Only load checkpoints created by this trusted local project.
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config, stats = saved["config"], saved["stats"]
    dataset_path = project_path(config["dataset"])
    split_dir = project_path(config["split_dir"])
    ids = read_split(split_dir, args.split)
    train_ids = saved["fingerprint"]["train_ids"]
    valid_ids = saved["fingerprint"]["valid_ids"]
    if set(ids) & set(train_ids):
        raise ValueError("Evaluation split overlaps the checkpoint training episodes")
    if args.split == "valid" and ids != valid_ids:
        raise ValueError("Validation split differs from the checkpoint's frozen validation IDs")
    if args.split == "test" and set(ids) & set(valid_ids):
        raise ValueError("Test episodes overlap the checkpoint validation episodes")
    dataset_hash = sha256(dataset_path)
    if dataset_hash != saved["fingerprint"]["dataset_sha256"]:
        raise ValueError("Evaluation HDF5 differs from the checkpoint's dataset fingerprint")
    if stats.get("train_demos") != train_ids:
        raise ValueError("Normalization provenance differs from the checkpoint training IDs")
    batch_size = int(config["batch_size"]) if args.batch_size is None else args.batch_size
    if batch_size < 1:
        raise ValueError("batch-size must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(config.get("deterministic", True))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(bool(config.get("deterministic", True)))
    dataset = LiftDataset(dataset_path, ids, stats, int(config["chunk_size"]),
                          config["camera_names"], config["state_keys"])
    model = ACTModel(dict(config, pretrained_backbone=False))
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()
    protocol = {
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_step": saved["step"], "train_split": config["train_split"],
        "dataset": str(dataset_path.resolve()), "dataset_sha256": dataset_hash,
        "split": args.split, "split_file_sha256": sha256(split_dir / (args.split + ".txt")),
        "episode_ids": ids, "episodes": len(ids), "observation_count": len(dataset),
        "chunk_size": config["chunk_size"], "state_keys": config["state_keys"],
        "camera_names": config["camera_names"], "normalization_stats": stats,
        "batch_size": batch_size, "device": str(device), "inference_dtype": "float32",
        "latent": "z=0; no target actions supplied to the model", "prediction_clipped": False,
        "raw_units": "Original seven OSC_POSE/gripper control inputs, before physical output scaling",
        "aggregation": "All observation start times; chunk target occurrences weighted equally; padding excluded",
        "comparison_note": "Compare raw metrics across models. Normalized metrics use each training subset's own std.",
        "interpretation": "Offline regression only; none of these errors is a closed-loop success rate.",
        "packages": {name: importlib.metadata.version(name) for name in ["torch", "torchvision", "numpy", "h5py"]},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "protocol.json", protocol)
    started = time.perf_counter()
    try:
        metrics = evaluate(model, dataset, stats, batch_size, device)
        summary = {"complete": True, "split": args.split, "checkpoint_step": saved["step"],
                   **metrics, "wall_seconds": time.perf_counter() - started,
                   "status": "offline_regression_not_a_success_rate_claim"}
        write_json(args.output / "summary.json", summary)
        labels = ["translation_x_input", "translation_y_input", "translation_z_input",
                  "rotation_x_input", "rotation_y_input", "rotation_z_input", "gripper_input"]
        with (args.output / "first_action_mae.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["dimension", "action_component", "raw_first_action_mae"])
            writer.writerows(zip(range(7), labels, metrics["raw_first_action_mae_per_dim"]))
    except Exception as exc:
        write_json(args.output / "summary.json", {"complete": False, "error": repr(exc),
                   "wall_seconds": time.perf_counter() - started})
        raise
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
