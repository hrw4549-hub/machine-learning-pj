"""Train a goal-conditioned ACT policy on scripted grasp demonstrations."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from act import ACT
from collect import DEV, TRAIN
try:
    from phase_policy import PhasePolicy
except ImportError:
    PhasePolicy = None

HORIZON = 6
WIDTH = 96


def dataset(root, split, limit):
    obs, command, meta, phase = [], [], [], []
    audit = Counter()
    for task in ("six", "dual"):
        seeds = (TRAIN if split == "train" else DEV)[task]
        for seed in seeds[:limit]:
            path = root / f"{task}_{split}" / f"{seed}.npz"
            if not path.exists():
                raise FileNotFoundError(path)
            with np.load(path) as row:
                budget = int(row["budget"])
                values, target, stages = row["obs"], row["commands"], row["phase"]
                expected = (6 if task == "six" else 3) * budget
                if int(row["seed"]) != seed or len(values) != expected or len(target) != expected:
                    raise ValueError(f"Invalid demonstration size or seed: {path}")
                if (not np.isfinite(values).all() or not np.isfinite(target).all() or
                        not np.isfinite(row["osc"]).all() or np.abs(row["osc"]).max() > 1.00001):
                    audit[f"{task}_invalid"] += 1
                    continue
                if not row["success"]:
                    audit[f"{task}_failed"] += 1
                    continue
                audit[f"{task}_retained"] += 1
                for start in range(0, expected, budget):
                    end = start + budget
                    index = np.arange(start, end)
                    obs.append(values[np.stack((np.maximum(start, index - 1), index), axis=-1)])
                    window = np.minimum(index[:, None] + np.arange(HORIZON), end - 1)
                    command.append(target[window])
                    phase.append(stages[window])
                    meta.append(np.broadcast_to(task == "dual", len(index)))
    if not obs:
        raise ValueError(f"No valid {split} examples.")
    return [np.concatenate(part) for part in (obs, command, meta, phase)], dict(audit)


def reconstruction(predicted, actual):
    pos = F.smooth_l1_loss(predicted[..., :3], actual[..., :3], beta=.02)
    rot = F.mse_loss(predicted[..., 3:5], actual[..., 3:5])
    grip = F.binary_cross_entropy_with_logits(predicted[..., 5], actual[..., 5])
    return 2 * pos + .12 * rot + .12 * grip


@torch.inference_mode()
def validate(model, obs, commands):
    model.eval()
    predicted = torch.cat([model(batch)[0] for batch in obs.split(512)])
    pos = torch.linalg.vector_norm((predicted[..., :3] - commands[..., :3]) / 5, dim=-1)
    grip = ((predicted[..., 5] >= 0) == (commands[..., 5] > .5)).float().mean()
    angle = torch.atan2(predicted[..., 4], predicted[..., 3]) - torch.atan2(commands[..., 4], commands[..., 3])
    angle = torch.atan2(torch.sin(angle), torch.cos(angle)).abs() * (90 / np.pi)
    return {"first_position_mae_mm": float(pos[:, 0].mean() * 1000), "chunk_mae_mm": float(pos.mean() * 1000),
            "gripper_accuracy": float(grip), "wrist_mae_deg": float(angle.mean())}


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    train_set, training_audit = dataset(args.data, "train", args.train_limit)
    dev_set, dev_audit = dataset(args.data, "dev", args.dev_limit)
    states, commands, dual, phases = [torch.from_numpy(value).cuda() for value in train_set]
    dev_states, dev_commands, _, _ = [torch.from_numpy(value).cuda() for value in dev_set]
    model_config = {"state_dim": states.shape[-1], "command_dim": commands.shape[-1], "horizon": HORIZON,
                    "width": WIDTH}
    phase_supervision = args.architecture == "phase"
    if phase_supervision and PhasePolicy is None:
        raise RuntimeError("PhasePolicy module is not included in this package.")
    model_class = PhasePolicy if phase_supervision else ACT
    model = model_class(**model_config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=3e-5)
    valid = torch.ones((args.batch, HORIZON), device="cuda", dtype=torch.bool)
    counts = dual.sum()
    weight = torch.where(dual, (~dual).sum() / counts, 1.)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {"model": model_config, "architecture": args.architecture,
              "seed": args.seed, "steps": args.steps, "batch": args.batch,
              "device": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
              "training_audit": training_audit, "validation_audit": dev_audit,
              "training_examples": len(states), "validation_examples": len(dev_states)}
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    started = perf_counter()
    with (args.output / "training.jsonl").open("w", encoding="utf8") as stream:
        for step in range(1, args.steps + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            selected = torch.multinomial(weight, args.batch, replacement=True)
            obs = states[selected]
            obs = obs.clone()
            obs[..., 9:15] += .002 * torch.randn_like(obs[..., 9:15])
            if phase_supervision:
                labels = phases[selected].long()
                pred, logits = model(obs, labels)
                auxiliary = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
                loss = reconstruction(pred, commands[selected]) + .15 * auxiliary
            else:
                pred, kl = model(obs, commands[selected], valid)
                loss = reconstruction(pred, commands[selected]) + .04 * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            if step % 500 == 0 or step == args.steps:
                metrics = {"step": step, "train_batch_loss": float(loss.detach()), "seconds": perf_counter() - started,
                           "validation": validate(model, dev_states, dev_commands)}
                torch.save({"model": model.state_dict(), "config": config, "step": step},
                           args.output / f"step_{step:06d}.pt")
                entry = json.dumps(metrics)
                stream.write(entry + "\n")
                stream.flush()
                print(entry, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=46129)
    parser.add_argument("--architecture", choices=("act", "phase"), default="act")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--dev-limit", type=int)
    train(parser.parse_args())
