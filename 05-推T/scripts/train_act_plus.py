"""Train ACT++ on the fixed 166 public + 10 human episodes and select by 2D dev seeds."""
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
    FastInRamDataset, PushTSequenceDataset, build_stationary_hold_dataset,
    load_pusht_bundle, sample_fast_mixed_batch,
)
from src.eval_common import evaluate_2d_policy
from src.models.act_plus import ACTPlus, ACTPlusPolicy, EMAModel, act_plus_loss, recalibrate_bn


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


def validate_offline(model: ACTPlus, val_ds: PushTSequenceDataset, norm: dict, device: torch.device, batch_size: int = 128) -> dict:
    loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    pos_mean = torch.tensor(norm["position_mean"], dtype=torch.float32, device=device)
    pos_std = torch.tensor(norm["position_std"], dtype=torch.float32, device=device)
    act_mean = torch.tensor(norm["action_mean"], dtype=torch.float32, device=device)
    act_std = torch.tensor(norm["action_std"], dtype=torch.float32, device=device)

    total_abs = 0.0
    total_coords = 0
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            imgs = batch["images"].to(device)
            pos = batch["agent_pos"].to(device)
            acts = batch["actions"].to(device)
            mask = batch["action_valid_mask"].to(device)
            pos_norm = (pos - pos_mean) / pos_std
            out = model(imgs, pos_norm)
            pred_abs = out["pred_delta_norm"] * act_std + act_mean
            m = mask.unsqueeze(-1).float()
            total_abs += float(((pred_abs - acts).abs() * m).sum().item())
            total_coords += int(mask.sum().item()) * 2
    model.train(was_training)
    return {"val_action_mae_px": total_abs / max(1, total_coords)}


def dev_score(summary: dict, step: int) -> tuple:
    return (
        summary["hold90_successes"],
        summary["final_hold90_successes"],
        summary["hold95_successes"],
        summary["mean_final_coverage"],
        -step,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, default=35000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--kl-max-beta", type=float, default=2.0)
    parser.add_argument("--kl-warmup-steps", type=int, default=2000)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--human-fraction", type=float, default=0.20)
    parser.add_argument("--hold-fraction", type=float, default=0.12)
    parser.add_argument("--hold-min-cov", type=float, default=0.935)
    parser.add_argument("--high-cov-threshold", type=float, default=0.85)
    parser.add_argument("--pub-tail-frames", type=int, default=0)
    parser.add_argument("--pub-tail-prob", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--temporal-ensemble", action="store_true")
    parser.add_argument("--ensemble-k", type=float, default=0.35)
    parser.add_argument("--exec-steps", type=int, default=4)
    parser.add_argument("--no-compile", dest="compile", action="store_false")
    parser.add_argument("--init-from", type=Path, default=None)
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
    norm = bundle.normalization
    dev_seeds_path = next(
        (p for p in (
            ROOT / "evidence" / "baseline" / "development_seeds.json",
            ROOT.parent / "PJ7_Task5" / "evidence" / "2d" / "development_seeds.json",
        ) if p.is_file()),
        None,
    )
    dev_seeds = json.loads(dev_seeds_path.read_text(encoding="utf-8"))["seeds"] if dev_seeds_path else list(range(10000, 10020))

    preload = device if device.type == "cuda" else None
    pub_ds = FastInRamDataset(
        bundle.public_train, obs_horizon=2, pred_horizon=16, preload_device=preload,
        tail_frames=args.pub_tail_frames,
    )
    hum_ds = FastInRamDataset(
        bundle.human_train, obs_horizon=2, pred_horizon=16, preload_device=preload,
        high_cov_threshold=args.high_cov_threshold,
    )
    hold_ds = None
    if args.hold_fraction > 0.0:
        cache_name = (
            "stationary_hold_cache.npz"
            if abs(args.hold_min_cov - 0.935) < 1e-6
            else f"stationary_hold_{int(round(args.hold_min_cov * 1000))}_cache.npz"
        )
        hold_ds = build_stationary_hold_dataset(
            bundle.human_train, num_samples=2000, obs_horizon=2, pred_horizon=16,
            seed=42000, cache_path=ROOT / "runs" / cache_name, preload_device=preload,
            min_cov=args.hold_min_cov,
        )
    val_ds = PushTSequenceDataset(bundle.public_valid, obs_horizon=2, pred_horizon=16, train=False, seed=args.seed)

    model = ACTPlus(
        obs_horizon=2, chunk_size=16, d_model=256, nhead=8,
        num_encoder_layers=args.num_layers, num_decoder_layers=args.num_layers, num_cvae_layers=args.num_layers,
        dim_feedforward=1024, latent_dim=32, dropout=args.dropout, pretrained=True,
        use_groupnorm=False,
    ).to(device)
    ema = EMAModel(model, max_decay=0.995, power=0.75)

    start_step = 0
    if args.init_from is not None:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=True)
        model.load_state_dict(init_ckpt["raw_model"], strict=True)
        ema.ema_model.load_state_dict(init_ckpt["model"], strict=True)
        start_step = int(init_ckpt["step"])
        ema.step_count = start_step
        if start_step >= args.steps:
            raise ValueError(f"start_step ({start_step}) must be < steps ({args.steps})")
        print(f"Initialized from {args.init_from} at step {start_step}", flush=True)

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("vision.stem.") and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("vision.stem.") and p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": other_params, "lr": args.lr},
        {"params": backbone_params, "lr": args.backbone_lr},
    ], weight_decay=args.weight_decay)
    scheduler = make_cosine_warmup_scheduler(optimizer, warmup_steps=500, total_steps=args.steps - start_step)
    train_model = model
    if args.compile and device.type == "cuda":
        try:
            train_model = torch.compile(model)
            print("Enabled torch.compile for ACT++ training", flush=True)
        except Exception as exc:
            print(f"torch.compile unavailable ({exc}); falling back to eager mode", flush=True)
            train_model = model

    pos_mean = torch.tensor(norm["position_mean"], dtype=torch.float32, device=device)
    pos_std = torch.tensor(norm["position_std"], dtype=torch.float32, device=device)
    act_mean = torch.tensor(norm["action_mean"], dtype=torch.float32, device=device)
    act_std = torch.tensor(norm["action_std"], dtype=torch.float32, device=device)

    config = vars(args).copy()
    config["output"] = str(out)
    config["init_from"] = str(args.init_from) if args.init_from is not None else None
    config["start_step"] = start_step
    config["action_mode"] = "absolute"
    config["use_groupnorm"] = False
    config["num_encoder_layers"] = args.num_layers
    config["num_decoder_layers"] = args.num_layers
    config["num_cvae_layers"] = args.num_layers
    config["dropout"] = args.dropout
    config["model"] = (
        f"ACTPlusV2(obs_horizon=2, 6x6_resnet18_bn, layers={args.num_layers}, "
        f"dropout={args.dropout}, absolute_actions, ema=0.995, "
        f"hold_min_cov={args.hold_min_cov:.3f}, high_cov_thr={args.high_cov_threshold:.2f}, "
        f"pub_tail_prob={args.pub_tail_prob:.2f})"
    )
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "normalization.json").write_text(json.dumps(norm, indent=2), encoding="utf-8")

    gen = torch.Generator().manual_seed(args.seed + 1 + start_step)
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
        imgs, pos_noisy, _, acts, mask = sample_fast_mixed_batch(
            pub_ds, hum_ds, args.batch_size, args.human_fraction, gen, device,
            state_noise_std=1.0, outline_aug_prob=0.25,
            hold_ds=hold_ds, hold_fraction=args.hold_fraction, high_cov_human_prob=0.50,
            pub_tail_prob=args.pub_tail_prob,
        )

        pos_norm = (pos_noisy - pos_mean) / pos_std
        target_action_norm = (acts - act_mean) / act_std

        optimizer.zero_grad(set_to_none=True)
        kl_w = args.kl_max_beta if args.kl_warmup_steps <= 0 else args.kl_max_beta * min(1.0, step / float(args.kl_warmup_steps))
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out_dict = train_model(imgs, pos_norm, target_action_norm, mask)
                losses = act_plus_loss(out_dict, target_action_norm, mask, kl_weight=kl_w)
        except Exception as exc:
            if step == 1 and train_model is not model:
                print(f"torch.compile forward failed ({exc}); falling back to eager mode", flush=True)
                train_model = model
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out_dict = train_model(imgs, pos_norm, target_action_norm, mask)
                    losses = act_plus_loss(out_dict, target_action_norm, mask, kl_weight=kl_w)
            else:
                raise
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
                print(json.dumps({"step": step, "loss": round(row[1], 4), "l1": round(row[2], 4),
                                  "kl": round(row[3], 3), "elapsed_s": round(elapsed, 1)}), flush=True)
            acc[:] = 0.0
            cnt = 0

        if step % args.eval_every == 0 or step == args.steps:
            recalibrate_bn(
                ema.ema_model, pub_ds, hum_ds, pos_mean, pos_std, device,
                sample_fast_mixed_batch, batch_size=64, num_batches=40,
                human_fraction=args.human_fraction,
                hold_ds=hold_ds, hold_fraction=args.hold_fraction,
            )
            val_metrics = validate_offline(ema.ema_model, val_ds, norm, device)
            ckpt_path = out / f"step_{step:06d}.pt"
            torch.save({
                "model": ema.ema_model.state_dict(),
                "raw_model": model.state_dict(),
                "step": step,
                "seed": args.seed,
                "normalization": norm,
                "config": config,
            }, ckpt_path)

            policy = ACTPlusPolicy(
                ema.ema_model, norm, device=device,
                temporal_ensemble=args.temporal_ensemble,
                ensemble_k=args.ensemble_k,
                exec_steps=args.exec_steps,
                action_mode="absolute",
            )
            summary = evaluate_2d_policy(
                policy, dev_seeds, obs_horizon=2, max_steps=300,
                output_dir=out / "dev" / f"step_{step:06d}",
            )
            cand = {"step": step, **val_metrics, "dev_summary": summary}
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
                "val_mae_px": round(val_metrics["val_action_mae_px"], 2),
            }), flush=True)

    shutil.copyfile(out / f"step_{args.steps:06d}.pt", out / "last.pt")
    print(f"Finished ACT++ seed={args.seed}, best_step={best_step}", flush=True)


if __name__ == "__main__":
    main()
