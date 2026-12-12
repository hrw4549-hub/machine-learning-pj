"""Train reference ACT on the existing 166 episodes and frozen human corrections."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from reference_act import (
    ROOT, REFERENCE_ROOT, MODEL_OPTIONS, PROTOCOL, ReferencePolicy,
    build_training_data, configure_runtime, evaluate_policy, normalization_dict,
)
from correction_data import sha256, write_json
from train_with_corrections import mixed_batch
from mini_wam.models.act import ActionPolicy, act_loss
from mini_wam.training.artifacts import append_csv, atomic_torch_save
from mini_wam.training.reproducibility import capture_random_states, restore_random_states
from mini_wam.training.steps import make_scheduler


FIELDS = ("observation_image", "agent_position", "action_chunk", "action_valid_mask")


@torch.inference_mode()
def validate_model(model, dataset, batch_size, device):
    was_training = model.training
    model.eval()
    absolute = first_absolute = 0.0
    coordinates = first_coordinates = 0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        generator=torch.Generator().manual_seed(729))
    for batch in loader:
        image, position, actions, valid = [batch[key].to(device) for key in FIELDS]
        prediction = model(image, position)
        absolute += float((prediction[valid] - actions[valid]).abs().sum())
        coordinates += int(valid.sum()) * 2
        first_absolute += float((prediction[:, 0] - actions[:, 0]).abs().sum())
        first_coordinates += len(position) * 2
    model.train(was_training)
    return {"val_prior_l1": absolute / coordinates,
            "val_first_action_l1": first_absolute / first_coordinates}


def source_hashes():
    paths = [Path(__file__), ROOT / "reference_act.py", ROOT / "correction_data.py",
             ROOT / "train_with_corrections.py", ROOT / "pusht_act.py",
             ROOT.parent / "local_runtime.py",
             REFERENCE_ROOT / "src/mini_wam/models/act.py",
             REFERENCE_ROOT / "src/mini_wam/data/act_dataset.py",
             REFERENCE_ROOT / "src/mini_wam/data/dataset.py",
             REFERENCE_ROOT / "src/mini_wam/data/image_cache.py",
             REFERENCE_ROOT / "src/mini_wam/evaluation/act.py",
             REFERENCE_ROOT / "src/mini_wam/training/steps.py",
             REFERENCE_ROOT / "src/mini_wam/training/reproducibility.py"]
    return {str(path.relative_to(ROOT.parent)): sha256(path) for path in paths}


def checkpoint_score(summary, step):
    return (summary["hold90_successes"], summary["mean_final_coverage"], -step)


def truncate_csv(path, completed_step):
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = [row for row in reader if int(row["step"]) <= completed_step]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development-seeds", type=Path, required=True)
    parser.add_argument("--image-cache", type=Path)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--evaluate-every", type=int, default=5000)
    parser.add_argument("--correction-fraction", type=float, default=.20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-step", type=int)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.checkpoint_every, args.evaluate_every) < 1:
        parser.error("Training counts must be positive")
    if not 0 <= args.warmup_steps < args.steps or not 0 < args.correction_fraction < 1:
        parser.error("Invalid warmup or human sampling fraction")
    target_step = args.stop_after_step or args.steps
    if not 1 <= target_step <= args.steps:
        parser.error("stop-after-step must fit the full training budget")
    configure_runtime(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    output = args.output.resolve()
    previous = None
    if args.resume:
        previous = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory or resume its checkpoint")
    public, human, validation, normalization, data_summary = build_training_data(
        args.snapshot, args.image_cache)
    development = json.loads(args.development_seeds.read_text(encoding="utf-8"))["seeds"]
    if len(development) != len(set(development)) or not development:
        raise ValueError("Development scene seeds must be nonempty and unique")
    config = {
        "model": {"name": "act", **MODEL_OPTIONS},
        "training": {"seed": args.seed, "batch_size": args.batch_size,
                     "train_steps": args.steps, "learning_rate": 1e-4,
                     "weight_decay": 1e-4, "warmup_steps": args.warmup_steps,
                     "gradient_clip_norm": 1.0, "beta": 10.0,
                     "precision": "float32", "correction_fraction": args.correction_fraction},
        "checkpoint_every": args.checkpoint_every, "evaluate_every": args.evaluate_every,
        "evaluation": PROTOCOL,
    }
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "torchvision", "numpy", "gym-pusht", "gymnasium", "pymunk",
                 "shapely", "lerobot", "datasets", "zarr", "numcodecs")}
    identity = {"config": config, "data": data_summary,
                "normalization": normalization_dict(normalization),
                "source_hashes": source_hashes(), "packages": versions,
                "device": str(device),
                "development_seeds_sha256": sha256(args.development_seeds)}
    data_identity = {"data": data_summary, "normalization": normalization_dict(normalization)}
    fingerprint = hashlib.sha256(json.dumps(data_identity, sort_keys=True).encode()).hexdigest()
    if previous and previous["experiment_identity"] != identity:
        raise ValueError("Resume configuration, source code or training data changed")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    write_json(output / "data_manifest.json", data_summary)
    write_json(output / "experiment_identity.json", identity)
    write_json(output / "correction_snapshot.json", json.loads(args.snapshot.read_text()))
    norm_values = normalization_dict(normalization)
    audit = {
        "dataset_fingerprint": fingerprint,
        "training_normalization": {
            "agent_position": {"mean": norm_values["position_mean"], "std": norm_values["position_std"]},
            "action": {"mean": norm_values["action_mean"], "std": norm_values["action_std"]},
            "std_floor": norm_values["std_floor"],
        },
    }
    write_json(output / "normalization.json", audit)
    runtime = {
        "python": sys.version, "executable": sys.executable, "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "packages": versions,
        "precision": "float32", "command": sys.argv,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    write_json(output / "runtime.json", runtime)
    if not previous:
        with (output / "pip_freeze.txt").open("w", encoding="utf-8") as handle:
            subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=handle, check=True)
    model = ActionPolicy(**{**MODEL_OPTIONS, "pretrained": previous is None}).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = make_scheduler(optimizer, args.warmup_steps, args.steps)
    generator = torch.Generator().manual_seed(args.seed + 1)
    start_step = 0
    elapsed_before = 0.0
    human_seen = 0
    candidates = []
    validation_history = []
    best_step = None
    if previous:
        model.load_state_dict(previous["model"], strict=True)
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        generator.set_state(previous["sampler_rng"])
        restore_random_states(previous["random_states"])
        start_step = previous["step"]
        elapsed_before = previous["elapsed_seconds"]
        human_seen = previous["human_samples_seen"]
        candidates = previous["candidates"]
        validation_history = previous["validation_history"]
        best_step = previous["best_step"]
        truncate_csv(output / "train_metrics.csv", start_step)
        if best_step is not None:
            shutil.copy2(output / f"step_{best_step:07d}.pt", output / "best.pt")
    if start_step >= target_step:
        raise ValueError("The requested stop must be after the saved step")
    metadata = {"architecture": "act_v1", "normalization": norm_values,
                "dataset_fingerprint": fingerprint, "task": "pusht"}
    started = time.perf_counter()
    totals = np.zeros(3)
    examples = 0
    print(json.dumps({"start_step": start_step, "target_step": target_step,
                      "training_seed": args.seed, "data": data_summary}), flush=True)
    for step in range(start_step + 1, target_step + 1):
        model.train()
        batch, human_count = mixed_batch(public, human, args.batch_size,
                                        args.correction_fraction, generator)
        human_seen += human_count
        image, position, actions, valid = [batch[key].to(device) for key in FIELDS]
        optimizer.zero_grad(set_to_none=True)
        prediction = model(image, position, actions, valid)
        losses = act_loss(prediction["actions"], actions, valid,
                          prediction["mu"], prediction["logvar"], beta=10.0)
        if not torch.isfinite(torch.stack(list(losses.values()))).all():
            raise FloatingPointError(f"Non-finite training loss at step {step}")
        losses["loss"].backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        totals += [float(losses[key].detach()) for key in ("loss", "action_l1", "kl")]
        examples += 1
        if step % 100 == 0 or step == target_step:
            row = {"step": step, "loss": totals[0] / examples,
                   "action_l1": totals[1] / examples, "kl": totals[2] / examples,
                   "learning_rate": optimizer.param_groups[0]["lr"],
                   "gradient_norm": float(gradient), "human_samples_seen": human_seen,
                   "elapsed_seconds": elapsed_before + time.perf_counter() - started}
            append_csv(output / "train_metrics.csv", list(row), row)
            write_json(output / "progress.json", {**row, "target_steps": args.steps,
                                                  "phase": "training", "seed": args.seed})
            print(json.dumps(row), flush=True)
            totals = np.zeros(3)
            examples = 0
        if step % args.checkpoint_every == 0 or step == target_step:
            val = {"step": step, **validate_model(model, validation, args.batch_size, device)}
            validation_history.append(val)
            write_json(output / "validation_metrics.json", validation_history)
        if step % args.evaluate_every == 0 or step == args.steps:
            candidate_path = output / f"step_{step:07d}.pt"
            atomic_torch_save({"model": model.state_dict(), "config": config,
                               "step": step, "metadata": metadata}, candidate_path)
            random_states = capture_random_states()
            write_json(output / "progress.json", {"step": step, "seed": args.seed,
                                                  "phase": "development_evaluation", "target_steps": args.steps})
            try:
                policy = ReferencePolicy(candidate_path, output / "normalization.json", str(device))
                summary = evaluate_policy(policy, development, output / "development" / f"step_{step:07d}",
                                          checkpoint_hash=sha256(candidate_path))
                del policy
            finally:
                restore_random_states(random_states)
                model.train()
            candidate = {"step": step, "summary": summary,
                         "checkpoint": candidate_path.name, "checkpoint_sha256": sha256(candidate_path)}
            previous_best = next((item for item in candidates if item["step"] == best_step), None)
            candidates.append(candidate)
            if previous_best is None or checkpoint_score(summary, step) > checkpoint_score(
                    previous_best["summary"], previous_best["step"]):
                best_step = step
                shutil.copy2(candidate_path, output / "best.pt")
            write_json(output / "selection.json", {"criterion": "hold90 successes, final coverage, earlier step",
                                                    "best_step": best_step, "candidates": candidates})
            print(json.dumps({"development_step": step, "best_step": best_step, **summary}), flush=True)
        if step % args.checkpoint_every == 0 or step == target_step:
            atomic_torch_save({
                "model": model.state_dict(), "config": config, "step": step, "metadata": metadata,
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "sampler_rng": generator.get_state(), "random_states": capture_random_states(),
                "experiment_identity": identity, "human_samples_seen": human_seen,
                "candidates": candidates, "best_step": best_step,
                "validation_history": validation_history,
                "elapsed_seconds": elapsed_before + time.perf_counter() - started,
            }, output / "last.pt")
    if target_step == args.steps:
        if best_step is None or not (output / "best.pt").is_file():
            raise RuntimeError("Full training ended without a selected checkpoint")
        write_json(output / "completed.json", {"complete": True, "steps": args.steps,
                    "seed": args.seed, "best_step": best_step, "best_sha256": sha256(output / "best.pt"),
                    "last_sha256": sha256(output / "last.pt"), "human_samples_seen": human_seen,
                    "elapsed_seconds": elapsed_before + time.perf_counter() - started})
    print(json.dumps({"stopped_at": target_step, "full_budget_complete": target_step == args.steps}), flush=True)


if __name__ == "__main__":
    main()
