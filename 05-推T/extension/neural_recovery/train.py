"""Train a fresh state-based ACT model from in-house Push-T demonstrations."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from act import ACT, DirectionalACT
from prepare_data import HORIZON, features

ACTION_SCALE = 20.


def loss(predicted, actual, mask):
    weight = mask * torch.linspace(1.4, .6, HORIZON, device=predicted.device)
    error = F.smooth_l1_loss(predicted, actual, beta=.12, reduction="none").mean(dim=-1)
    return (error * weight).sum() / weight.sum()


@torch.inference_mode()
def evaluate(model, groups, states, actions, mask):
    model.eval()
    report = {}
    for name, indices in groups.items():
        predictions = torch.cat([model(states[batch])[0] for batch in indices.split(512)])
        delta = predictions - actions[indices]
        report[name] = {
            "first_rmse_mm": float(delta[:, 0].square().sum(-1).mean().sqrt() * (1000 / ACTION_SCALE)),
            "chunk_rmse_mm": float(delta[mask[indices]].square().sum(-1).mean().sqrt() * (1000 / ACTION_SCALE)),
        }
    return report


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for a CPU run.")
    device = torch.device(args.device)
    model_class = DirectionalACT if args.architecture == "directional" else ACT
    model = model_class(width=args.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=4e-5)
    data = np.load(args.data)
    if set(data["seed"][data["train"]]) & set(data["seed"][~data["train"]]):
        raise ValueError("Training and validation share scenario seeds.")
    include = data["train"] & (~data["disturbed"] if args.data_mode == "clean" else True)
    states = torch.as_tensor(features(data["obs"]), device=device)
    actions = torch.as_tensor((data["actions"] - data["obs"][:, 1, None, :2]) * ACTION_SCALE, device=device)
    mask = torch.as_tensor(data["mask"], device=device)
    ids = torch.as_tensor(np.flatnonzero(include), device=device)
    motion = torch.as_tensor(data["motion"][include], device=device)
    probs = torch.where(motion > .002, 1., .30)
    if args.data_mode == "mixed":
        disturbed = torch.as_tensor(data["disturbed"][include], device=device)
        # Match total sampling mass across clean and disturbance windows.
        probs[disturbed] *= probs[~disturbed].sum() / probs[disturbed].sum()
    groups = {name: torch.as_tensor(np.flatnonzero(~data["train"] & flag), device=device) for name, flag in
              (("clean", ~data["disturbed"]), ("disturbed", data["disturbed"]))}
    args.output.mkdir(parents=True, exist_ok=True)
    config = {"seed": args.seed, "device": str(device), "steps": args.steps, "batch": args.batch,
              "data_mode": args.data_mode, "width": args.width, "horizon": HORIZON,
              "training_windows": len(ids), "data_sha256": sha256(args.data.read_bytes()).hexdigest(),
              "torch": str(torch.__version__), "kl_weight": args.kl, "architecture": args.architecture}
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    started = perf_counter()
    save_steps = set(range(1000, args.steps + 1, 1000)) | {args.steps}
    avg = torch.zeros((), device=device)
    log_count = 0
    with (args.output / "training.jsonl").open("w", encoding="utf-8") as log:
        for step in range(1, args.steps + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            batch = ids[torch.multinomial(probs, args.batch, replacement=True)]
            obs = states[batch] + .006 * torch.randn_like(states[batch])
            predicted, kl = model(obs, actions[batch], mask[batch])
            recon = loss(predicted, actions[batch], mask[batch])
            objective = recon + args.kl * kl
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            schedule.step()
            avg += objective.detach()
            log_count += 1
            if step % 250 == 0 or step in save_steps:
                row = {"step": step, "objective": float(avg / log_count), "auxiliary_loss": float(kl.detach()),
                       "seconds": perf_counter() - started}
                avg.zero_()
                log_count = 0
                if step in save_steps:
                    row["offline_validation"] = evaluate(model, groups, states, actions, mask)
                    path = args.output / f"step_{step:06d}.pt"
                    torch.save({"model": model.state_dict(), "config": config, "step": step}, path)
                payload = json.dumps(row)
                log.write(payload + "\n")
                log.flush()
                print(payload, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-mode", choices=("clean", "mixed"), required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=46501)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--kl", type=float, default=.035)
    parser.add_argument("--architecture", choices=("cvae", "directional"), default="cvae")
    train(parser.parse_args())
