"""Train Diffusion Policy (DDIM + ConditionalUnet1D + GroupNorm SpatialSoftmax ResNet18) on Push-T."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (
    FastInRamDataset, build_stationary_hold_dataset,
    load_pusht_bundle, sample_fast_mixed_batch,
)
from src.eval_common import evaluate_2d_policy
from src.models.act_plus import EMAModel
from src.models.diffusion_policy import DiffusionPushTInference, DiffusionPushTPolicy


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_cosine_warmup_scheduler(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def dev_score(summary: dict, step: int) -> tuple:
    return (
        summary["hold90_successes"],
        summary["final_hold90_successes"],
        summary["mean_final_coverage"],
        -step,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--human-fraction", type=float, default=0.20)
    parser.add_argument("--hold-fraction", type=float, default=0.12)
    parser.add_argument("--eval-every", type=int, default=10000)
    parser.add_argument("--exec-steps", type=int, default=8)
    parser.add_argument("--num-inference-steps", type=int, default=16)
    parser.add_argument("--no-compile", dest="compile", action="store_false")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    bundle = load_pusht_bundle(include_human=True, pred_horizon=16)
    dev_seeds_path = next(
        (p for p in (
            ROOT / "evidence" / "baseline" / "development_seeds.json",
            ROOT.parent / "PJ7_Task5" / "evidence" / "2d" / "development_seeds.json",
        ) if p.is_file()),
        None,
    )
    dev_seeds = json.loads(dev_seeds_path.read_text(encoding="utf-8"))["seeds"] if dev_seeds_path else list(range(10000, 10020))

    preload = device if device.type == "cuda" else None
    pub_ds = FastInRamDataset(bundle.public_train, obs_horizon=2, pred_horizon=16, preload_device=preload)
    hum_ds = FastInRamDataset(bundle.human_train, obs_horizon=2, pred_horizon=16, preload_device=preload)
    hold_ds = None
    if args.hold_fraction > 0.0:
        hold_ds = build_stationary_hold_dataset(
            bundle.human_train, num_samples=2000, obs_horizon=2, pred_horizon=16,
            seed=42000, cache_path=ROOT / "runs" / "stationary_hold_cache.npz", preload_device=preload,
        )

    model = DiffusionPushTPolicy(
        obs_horizon=2, pred_horizon=16, keypoint_channels=64,
        num_train_timesteps=100, num_inference_steps=args.num_inference_steps,
        pretrained=True,
    ).to(device)
    ema = EMAModel(model, max_decay=0.9999, power=0.75)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    scheduler = make_cosine_warmup_scheduler(optimizer, warmup_steps=500, total_steps=args.steps)
    train_model = model
    if args.compile and device.type == "cuda":
        try:
            train_model = torch.compile(model)
            print("Enabled torch.compile for Diffusion training", flush=True)
        except Exception as exc:
            print(f"torch.compile unavailable ({exc}); falling back to eager mode", flush=True)
            train_model = model

    config = vars(args).copy()
    config["output"] = str(out)
    config["model"] = "DiffusionPushTPolicy(GroupNormResNet18+SpatialSoftmax, ConditionalUnet1D, DDIM100/16)"
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    gen = torch.Generator().manual_seed(args.seed + 1)
    csv_path = out / "train_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["step", "mse_loss", "lr", "elapsed_s"])

    candidates = []
    best_step = None
    best_score = None
    started = time.perf_counter()
    acc_loss = 0.0
    cnt = 0

    for step in range(1, args.steps + 1):
        model.train()
        imgs, pos, _, acts, _ = sample_fast_mixed_batch(
            pub_ds, hum_ds, args.batch_size, args.human_fraction, gen, device,
            state_noise_std=2.0, outline_aug_prob=0.25,
            hold_ds=hold_ds, hold_fraction=args.hold_fraction, high_cov_human_prob=0.50,
        )

        optimizer.zero_grad(set_to_none=True)
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = train_model(imgs, pos, acts)
        except Exception as exc:
            if step == 1 and train_model is not model:
                print(f"torch.compile forward failed ({exc}); falling back to eager mode", flush=True)
                train_model = model
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = train_model(imgs, pos, acts)
            else:
                raise
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        ema.update(model)

        acc_loss += float(loss.item())
        cnt += 1

        if step % 500 == 0 or step == args.steps:
            elapsed = time.perf_counter() - started
            row = [step, acc_loss / cnt, optimizer.param_groups[0]["lr"], elapsed]
            with csv_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)
            if step % 2000 == 0:
                print(json.dumps({"step": step, "mse_loss": round(row[1], 5), "elapsed_s": round(elapsed, 1)}), flush=True)
            acc_loss = 0.0
            cnt = 0

        if step % args.eval_every == 0 or step == args.steps:
            ckpt_path = out / f"step_{step:06d}.pt"
            torch.save({
                "model": ema.ema_model.state_dict(),
                "raw_model": model.state_dict(),
                "step": step,
                "seed": args.seed,
                "config": config,
            }, ckpt_path)

            policy = DiffusionPushTInference(
                ema.ema_model, device=device, exec_steps=args.exec_steps, seed=args.seed,
            )
            summary = evaluate_2d_policy(
                policy, dev_seeds, obs_horizon=2, max_steps=300,
                output_dir=out / "dev" / f"step_{step:06d}",
            )
            cand = {"step": step, "dev_summary": summary}
            candidates.append(cand)
            score = dev_score(summary, step)
            if best_score is None or score > best_score:
                best_score = score
                best_step = step
                shutil.copyfile(ckpt_path, out / "best.pt")
            (out / "selection.json").write_text(
                json.dumps({"best_step": best_step, "candidates": candidates}, indent=2),
                encoding="utf-8",
            )
            print(json.dumps({
                "dev_eval_step": step,
                "best_step": best_step,
                "hold90": f"{summary['hold90_successes']}/20",
                "final_hold90": f"{summary['final_hold90_successes']}/20",
                "mean_final_cov": round(summary["mean_final_coverage"], 4),
            }), flush=True)

    shutil.copyfile(out / f"step_{args.steps:06d}.pt", out / "last.pt")
    print(f"Finished Diffusion Policy seed={args.seed}, best_step={best_step}", flush=True)


if __name__ == "__main__":
    main()
