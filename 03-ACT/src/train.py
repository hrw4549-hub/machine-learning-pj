"""Train the pinned upstream ACT adaptation on the provided Lift HDF5.

Run from project root: python -m src.train --split train_20 --output runs/lift20
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from .data import LiftDataset, make_stats, read_split
from .model import ACTModel
from .training_options import augment_images, learning_rate_factor, validate_resume_config


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def masked_l1(pred, target, is_pad):
    valid = (~is_pad).unsqueeze(-1).expand_as(pred)
    count = valid.sum()
    if count.item() == 0:
        raise ValueError("No valid action targets in batch")
    return (pred - target).abs().masked_select(valid).sum() / count


def losses(result, batch, kl_weight):
    l1 = masked_l1(result["pred_actions"], batch["actions"], batch["is_pad"])
    mu, logvar = result["mu"].float(), result["logvar"].float()
    # Match ACT: sum latent dimensions, average examples, then multiply beta.
    kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(dim=1).mean()
    return l1 + kl_weight * kl, l1, kl


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.inference_mode()
def validate(model, dataset, batch_size, device):
    model.eval()
    absolute, count, first_absolute, first_count = 0.0, 0, 0.0, 0
    # z=0: validate the policy actually used at deployment, without target leakage.
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
        batch = move_batch(batch, device)
        pred = model(batch["state"], batch["images"])["pred_actions"]
        valid = (~batch["is_pad"]).unsqueeze(-1).expand_as(pred)
        error = (pred - batch["actions"]).abs()
        absolute += error.masked_select(valid).sum().item()
        count += valid.sum().item()
        first_absolute += error[:, 0].sum().item()
        first_count += error[:, 0].numel()
    return {"val_prior_l1": absolute / count, "val_first_action_l1": first_absolute / first_count}


def save_checkpoint(path, value):
    temporary = Path(str(path) + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def write_history(path, history):
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/lift_act.json")
    parser.add_argument("--split", choices=["train_20", "train_50", "train_100"], default="train_20")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-hours", type=float, default=11.9, help="Graceful per-invocation limit; must be <=12")
    parser.add_argument("--resume", help="Trusted project last.pt only")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    config["train_split"] = args.split
    if args.seed is not None:
        config["seed"] = args.seed
    if not 0 < args.max_hours <= 12:
        raise ValueError("max-hours must be in (0,12]")
    if args.steps is not None:
        config["steps"] = args.steps
    if args.eval_every is not None:
        config["eval_every"] = args.eval_every
    if min(config["steps"], config["eval_every"], config["batch_size"]) < 1:
        raise ValueError("steps, eval_every, batch_size must be positive")
    output = Path(args.output)
    if args.resume and (Path(args.resume).resolve().parent != output.resolve() or Path(args.resume).name != "last.pt"):
        raise ValueError("Resume requires last.pt in the same output directory; use a new run for a different experiment")
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"Nonempty run directory: {output}; use a new directory or --resume")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use --device cpu explicitly for a smoke test.")
    torch.set_num_threads(4)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config["deterministic"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(config["deterministic"])
    train_ids = read_split(config["split_dir"], args.split)
    valid_ids = read_split(config["split_dir"], "valid")
    test_ids = read_split(config["split_dir"], "test")
    if set(train_ids) & (set(valid_ids) | set(test_ids)) or set(valid_ids) & set(test_ids):
        raise ValueError("Episode split leakage")
    stats = make_stats(config["dataset"], train_ids, config["state_keys"])
    dataset_args = dict(hdf5_path=config["dataset"], stats=stats,
                        chunk_size=config["chunk_size"], camera_names=config["camera_names"],
                        state_keys=config["state_keys"])
    train = LiftDataset(demos=train_ids, **dataset_args)
    valid = LiftDataset(demos=valid_ids, **dataset_args)
    sample = train[0]
    if sample["state"].shape != (config["state_dim"],) or sample["actions"].shape[-1] != config["action_dim"]:
        raise ValueError("Configured state/action dimensions do not match dataset")
    dataset_hash = sha256(config["dataset"])
    with h5py.File(config["dataset"], "r") as handle:
        env_args = json.loads(handle["data"].attrs["env_args"])
    fingerprint = {"dataset_sha256": dataset_hash, "train_ids": train_ids, "valid_ids": valid_ids}
    model_config = dict(config)
    if args.resume:
        model_config["pretrained_backbone"] = False
    model = ACTModel(model_config).to(device)
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]},
        {"params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad],
         "lr": config["lr_backbone"]},
    ], lr=config["lr"], weight_decay=config["weight_decay"])
    milestones = set(config.get("checkpoint_steps", []))
    amp = bool(config["amp"] and device.type == "cuda")
    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[config["amp_dtype"]]
    if amp and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Configured bfloat16 AMP unsupported; set amp=false in a separate run config")
    scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_dtype == torch.float16)
    generator = torch.Generator().manual_seed(config["seed"] + 1)
    history, best, best_step, start_step, elapsed_before = [], float("inf"), 0, 0, 0.0
    skipped_updates = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint["fingerprint"] != fingerprint:
            raise ValueError("Resume data/split fingerprint differs")
        validate_resume_config(checkpoint["config"], config)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        generator.set_state(checkpoint["sampler_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        history = checkpoint["history"]
        best, best_step, start_step = checkpoint["best_val"], checkpoint["best_step"], checkpoint["step"]
        elapsed_before = checkpoint["elapsed_seconds"]
        skipped_updates = checkpoint.get("amp_skipped_updates", 0)
        if config["steps"] < start_step:
            raise ValueError("Resume target steps cannot be less than saved step")
        if config["steps"] == start_step and (output / "summary.json").exists():
            try:
                previous = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                previous = {}
            if previous.get("steps") == start_step and previous.get("status", "").startswith("training_complete"):
                print(json.dumps({"already_complete": str(output), "steps": start_step}), flush=True)
                return
            preserved = output / ("summary.before_finalization_" + sha256(output / "summary.json")[:12] + ".json")
            if not preserved.exists():
                preserved.write_bytes((output / "summary.json").read_bytes())
    runtime = {
        "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_episodes": len(train_ids), "train_transitions": len(train),
        "valid_episodes": len(valid_ids), "valid_transitions": len(valid),
        "dataset_sha256": dataset_hash, "command": sys.argv,
        "selection_metric": config["checkpoint_selection"], "test_data_used": False,
    }
    write_json(output / "config.json", config)
    write_json(output / "stats.json", stats)
    write_json(output / "runtime.json", runtime)
    write_json(output / "splits.json", fingerprint)
    write_json(output / "env_args.json", env_args)
    with open(output / "pip_freeze.txt", "w", encoding="utf-8") as stream:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True)
    print(json.dumps(runtime, ensure_ascii=False), flush=True)
    started = time.perf_counter()
    if not history:
        baseline = validate(model, valid, config["batch_size"], device)
        history.append({"step": 0, "train_loss": "", "train_l1": "", "train_kl": "",
                        **baseline, "elapsed_seconds": time.perf_counter() - started})
        write_history(output / "metrics.csv", history)
        print(json.dumps(history[-1]), flush=True)
    else:
        write_history(output / "metrics.csv", history)
    sums, interval_count = np.zeros(3), 0
    stopped_for_walltime = False
    step, elapsed = start_step, elapsed_before
    for step in range(start_step + 1, config["steps"] + 1):
        model.train()
        factor = learning_rate_factor(step, config)
        optimizer.param_groups[0]["lr"] = config["lr"] * factor
        optimizer.param_groups[1]["lr"] = config["lr_backbone"] * factor
        indices = torch.randint(len(train), (config["batch_size"],), generator=generator).tolist()
        batch = move_batch(default_collate([train[i] for i in indices]), device)
        batch["images"] = augment_images(batch["images"], config.get("image_shift_pixels", 0))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
            result = model(batch["state"], batch["images"], batch["actions"], batch["is_pad"])
            loss, l1, kl = losses(result, batch, config["kl_weight"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"], error_if_nonfinite=not scaler.is_enabled())
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old_scale:
            skipped_updates += 1
        sums += [loss.item(), l1.item(), kl.item()]
        interval_count += 1
        stopped_for_walltime = step < config["steps"] and time.perf_counter() - started >= args.max_hours * 3600
        if step % config["eval_every"] == 0 or step == config["steps"] or step in milestones or stopped_for_walltime:
            metrics = validate(model, valid, config["batch_size"], device)
            elapsed = elapsed_before + time.perf_counter() - started
            row = {"step": step, "train_loss": sums[0] / interval_count,
                   "train_l1": sums[1] / interval_count, "train_kl": sums[2] / interval_count,
                   **metrics, "elapsed_seconds": elapsed}
            history.append(row)
            inference = {"format_version": 1, "model": model.state_dict(), "config": config,
                         "stats": stats, "step": step, "metrics": metrics, "fingerprint": fingerprint,
                         "env_args": env_args}
            if metrics["val_prior_l1"] < best:
                best, best_step = metrics["val_prior_l1"], step
                save_checkpoint(output / "best.pt", inference)
            if step in milestones:
                save_checkpoint(output / f"step_{step:06d}.pt", inference)
            state = {**inference, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                     "sampler_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                     "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                     "history": history, "best_val": best, "best_step": best_step,
                     "elapsed_seconds": elapsed, "amp_skipped_updates": skipped_updates}
            save_checkpoint(output / "last.pt", state)
            write_history(output / "metrics.csv", history)
            print(json.dumps(row), flush=True)
            sums, interval_count = np.zeros(3), 0
            write_json(output / "progress.json", {"step": step, "target_steps": config["steps"],
                       "best_step": best_step, "elapsed_seconds": elapsed,
                       "learning_rates": [group["lr"] for group in optimizer.param_groups],
                       "status": "walltime_limit" if stopped_for_walltime else "running"})
        if stopped_for_walltime:
            break
    write_json(output / "summary.json", {**runtime, "steps": step, "target_steps": config["steps"], "best_step": best_step,
                                        "best_val_prior_l1": best, "elapsed_seconds": elapsed,
                                        "amp_skipped_updates": skipped_updates,
                                        "finalized_without_training_updates": start_step == config["steps"],
                                        "status": "walltime_limit_checkpoint_saved" if stopped_for_walltime else "training_complete_not_a_success_rate_claim"})
    write_json(output / "progress.json", {"step": step, "target_steps": config["steps"],
               "best_step": best_step, "elapsed_seconds": elapsed,
               "status": "walltime_limit" if stopped_for_walltime else "complete"})


if __name__ == "__main__":
    main()
