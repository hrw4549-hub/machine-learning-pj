"""Train Dual-View ACT++ (Global 96x96 + Goal-Crop 96x96) from teacher demos + optional Handoff-DAgger."""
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

from src.data import CompactDualViewDataset, sample_dual_view_batch
from src.eval_common import evaluate_2d_policy
from src.models.act_plus import ACTPlus, ACTPlusPolicy, EMAModel, act_plus_loss, recalibrate_bn_dual_view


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
        return max(0.05, 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def dev_score(summary: dict, step: int) -> tuple:
    return (
        summary["hold95_successes"] + summary["hold90_successes"],
        summary["final_hold95_successes"],
        summary["final_hold90_successes"],
        summary["mean_final_coverage"],
        -step,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--extra-dir", type=Path, default=None)
    parser.add_argument("--extra-fraction", type=float, default=0.0)
    parser.add_argument("--dagger-dir", type=Path, default=None)
    parser.add_argument("--dagger-fraction", type=float, default=0.0)
    parser.add_argument("--hold-dir", type=Path, default=None)
    parser.add_argument("--hold-fraction", type=float, default=0.0)
    parser.add_argument("--high-cov-prob", type=float, default=0.35)
    parser.add_argument("--high-cov-threshold", type=float, default=0.88)
    parser.add_argument("--steps", type=int, default=35000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--kl-max-beta", type=float, default=1.0)
    parser.add_argument("--kl-warmup-steps", type=int, default=2000)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--state-noise-std", type=float, default=2.0)
    parser.add_argument("--outline-aug-prob", type=float, default=0.30)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--exec-steps", type=int, default=4)
    parser.add_argument("--no-compile", dest="compile", action="store_false")
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    dev_seeds_path = next(
        (p for p in (
            ROOT.parent / "evidence" / "baseline" / "development_seeds.json",
            ROOT.parent / "PJ7_Task5" / "evidence" / "2d" / "development_seeds.json",
        ) if p.is_file()),
        None,
    )
    dev_seeds = json.loads(dev_seeds_path.read_text(encoding="utf-8"))["seeds"] if dev_seeds_path else list(range(10000, 10020))

    main_ds = CompactDualViewDataset(
        args.data_dir, obs_horizon=2, pred_horizon=16, high_cov_threshold=args.high_cov_threshold, mmap=True
    )
    dagger_ds = None
    if args.dagger_dir is not None and args.dagger_fraction > 0.0:
        dagger_ds = CompactDualViewDataset(
            args.dagger_dir, obs_horizon=2, pred_horizon=16, high_cov_threshold=args.high_cov_threshold, mmap=True
        )
        print(f"Loaded DAgger dataset: {len(dagger_ds)} samples from {args.dagger_dir}", flush=True)
    extra_ds = None
    if args.extra_dir is not None and args.extra_fraction > 0.0:
        extra_ds = CompactDualViewDataset(
            args.extra_dir, obs_horizon=2, pred_horizon=16, high_cov_threshold=args.high_cov_threshold, mmap=True
        )
        print(f"Loaded extra dataset: {len(extra_ds)} samples from {args.extra_dir}", flush=True)
    hold_ds = None
    if args.hold_dir is not None and args.hold_fraction > 0.0:
        hold_ds = CompactDualViewDataset(
            args.hold_dir, obs_horizon=2, pred_horizon=16, high_cov_threshold=args.high_cov_threshold, mmap=True
        )
        print(f"Loaded hold dataset: {len(hold_ds)} samples from {args.hold_dir}", flush=True)

    norm = json.loads((Path(args.data_dir) / "normalization.json").read_text(encoding="utf-8"))

    model = ACTPlus(
        obs_horizon=2,
        chunk_size=16,
        d_model=256,
        nhead=8,
        num_encoder_layers=args.num_layers,
        num_decoder_layers=args.num_layers,
        num_cvae_layers=args.num_layers,
        dim_feedforward=1024,
        latent_dim=32,
        dropout=args.dropout,
        pretrained=True,
        use_groupnorm=False,
        dual_view=True,
    ).to(device)
    ema = EMAModel(model, max_decay=0.995, power=0.75)

    start_step = 0
    if args.init_from is not None:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=True)
        model.load_state_dict(init_ckpt["raw_model"], strict=True)
        ema.ema_model.load_state_dict(init_ckpt["model"], strict=True)
        start_step = int(init_ckpt["step"])
        ema.step_count = start_step
        if "normalization" in init_ckpt:
            norm = init_ckpt["normalization"]
        if start_step >= args.steps:
            raise ValueError(f"start_step ({start_step}) must be < steps ({args.steps})")
        print(f"Initialized dual-view ACT++ from {args.init_from} at step {start_step}", flush=True)

    backbone_params = [
        p for n, p in model.named_parameters()
        if (n.startswith("vision.stem.") or n.startswith("vision_crop.stem.")) and p.requires_grad
    ]
    other_params = [
        p for n, p in model.named_parameters()
        if not (n.startswith("vision.stem.") or n.startswith("vision_crop.stem.")) and p.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        [{"params": other_params, "lr": args.lr}, {"params": backbone_params, "lr": args.backbone_lr}],
        weight_decay=args.weight_decay,
    )
    scheduler = make_cosine_warmup_scheduler(optimizer, warmup_steps=500, total_steps=args.steps - start_step)

    train_model = model
    if args.compile and device.type == "cuda":
        try:
            train_model = torch.compile(model)
            print("Enabled torch.compile for Dual-View ACT++", flush=True)
        except Exception as exc:
            print(f"torch.compile unavailable ({exc}); falling back to eager mode", flush=True)
            train_model = model

    pos_mean = torch.tensor(norm["position_mean"], dtype=torch.float32, device=device)
    pos_std = torch.tensor(norm["position_std"], dtype=torch.float32, device=device)
    act_mean = torch.tensor(norm["action_mean"], dtype=torch.float32, device=device)
    act_std = torch.tensor(norm["action_std"], dtype=torch.float32, device=device)

    config = vars(args).copy()
    config["data_dir"] = str(args.data_dir)
    config["extra_dir"] = str(args.extra_dir) if args.extra_dir is not None else None
    config["dagger_dir"] = str(args.dagger_dir) if args.dagger_dir is not None else None
    config["hold_dir"] = str(args.hold_dir) if args.hold_dir is not None else None
    config["init_from"] = str(args.init_from) if args.init_from is not None else None
    config["output"] = str(out)
    config["start_step"] = start_step
    config["dual_view"] = True
    config["action_mode"] = "absolute"
    config["use_groupnorm"] = False
    config["num_encoder_layers"] = args.num_layers
    config["num_decoder_layers"] = args.num_layers
    config["num_cvae_layers"] = args.num_layers
    config["model"] = f"ACTPlusDualView(obs_horizon=2, dual_6x6_resnet18_bn, layers={args.num_layers}, ema=0.995)"
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "normalization.json").write_text(json.dumps(norm, indent=2), encoding="utf-8")

    gen = torch.Generator().manual_seed(args.seed + 101 + start_step)
    csv_path = out / "train_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["step", "loss", "action_l1", "kl", "lr", "elapsed_s"])

    candidates = []
    best_step = None
    best_score = None
    started = time.perf_counter()
    acc = np.zeros(3)
    cnt = 0

    for step in range(start_step + 1, args.steps + 1):
        model.train()
        imgs, pos_noisy, acts, mask = sample_dual_view_batch(
            main_ds,
            dagger_ds,
            args.batch_size,
            args.dagger_fraction,
            args.high_cov_prob,
            gen,
            device,
            state_noise_std=args.state_noise_std,
            outline_aug_prob=args.outline_aug_prob,
            extra_ds=extra_ds,
            extra_fraction=args.extra_fraction,
            hold_ds=hold_ds,
            hold_fraction=args.hold_fraction,
        )
        pos_norm = (pos_noisy - pos_mean) / pos_std
        target_act_norm = (acts - act_mean) / act_std

        optimizer.zero_grad(set_to_none=True)
        kl_w = args.kl_max_beta if args.kl_warmup_steps <= 0 else args.kl_max_beta * min(1.0, (step - start_step) / float(args.kl_warmup_steps))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out_dict = train_model(imgs, pos_norm, target_act_norm, mask)
            losses = act_plus_loss(out_dict, target_act_norm, mask, kl_weight=kl_w)

        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        ema.update(model)

        acc += [float(losses["loss"].item()), float(losses["action_l1"].item()), float(losses["kl"].item())]
        cnt += 1

        if step % 500 == 0 or step == args.steps:
            elapsed = time.perf_counter() - started
            row = [step, acc[0] / cnt, acc[1] / cnt, acc[2] / cnt, optimizer.param_groups[0]["lr"], elapsed]
            with csv_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)
            if step % 1000 == 0:
                print(json.dumps({"step": step, "loss": round(row[1], 4), "l1": round(row[2], 4), "kl": round(row[3], 3), "elapsed_s": round(elapsed, 1)}), flush=True)
            acc[:] = 0.0
            cnt = 0

        if step % args.eval_every == 0 or step == args.steps:
            recalibrate_bn_dual_view(
                ema.ema_model,
                main_ds,
                dagger_ds,
                pos_mean,
                pos_std,
                device,
                sample_dual_view_batch,
                batch_size=64,
                num_batches=40,
                dagger_fraction=args.dagger_fraction,
                high_cov_prob=args.high_cov_prob,
                extra_ds=extra_ds,
                extra_fraction=args.extra_fraction,
                hold_ds=hold_ds,
                hold_fraction=args.hold_fraction,
            )
            ckpt_path = out / f"step_{step:06d}.pt"
            torch.save(
                {
                    "model": ema.ema_model.state_dict(),
                    "raw_model": model.state_dict(),
                    "step": step,
                    "seed": args.seed,
                    "normalization": norm,
                    "config": config,
                },
                ckpt_path,
            )
            policy = ACTPlusPolicy(
                ema.ema_model,
                norm,
                device=device,
                temporal_ensemble=False,
                exec_steps=args.exec_steps,
                action_mode="absolute",
            )
            summary = evaluate_2d_policy(
                policy, dev_seeds, obs_horizon=2, max_steps=300, output_dir=out / "dev" / f"step_{step:06d}"
            )
            candidates.append({"step": step, "dev_summary": summary})
            sc = dev_score(summary, step)
            if best_score is None or sc > best_score:
                best_score = sc
                best_step = step
                shutil.copyfile(ckpt_path, out / "best.pt")
            (out / "selection.json").write_text(
                json.dumps({"best_step": best_step, "candidates": candidates}, indent=2), encoding="utf-8"
            )
            print(
                json.dumps({
                    "dev_eval_step": step,
                    "best_step": best_step,
                    "hold90": f"{summary['hold90_successes']}/20",
                    "hold95": f"{summary['hold95_successes']}/20",
                    "final_hold90": f"{summary['final_hold90_successes']}/20",
                    "final_hold95": f"{summary['final_hold95_successes']}/20",
                    "mean_final_cov": round(summary["mean_final_coverage"], 4),
                }),
                flush=True,
            )

    shutil.copyfile(out / f"step_{args.steps:06d}.pt", out / "last.pt")
    print(f"Finished Dual-View ACT++ seed={args.seed}, best_step={best_step}", flush=True)


if __name__ == "__main__":
    main()
