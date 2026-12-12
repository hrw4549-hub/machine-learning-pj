"""Evaluate ACT++ or Diffusion Policy on Panda MuJoCo Push-T with frozen 20-seed or dev-seed protocol."""
from __future__ import annotations

import argparse
from collections import deque
import gzip
import json
from pathlib import Path
import sys
import time

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval_common import classify_episode, coverage_metrics, summarize_rows
from src.models.act_plus import ACTPlus, ACTPlusPolicy
from src.panda_env import CalibratedPandaPushT, rp


def load_policy(args, device: torch.device):
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.policy_type == "act_plus":
        cfg = ckpt.get("config", {})
        use_gn = bool(cfg.get("use_groupnorm", True))
        act_mode = str(cfg.get("action_mode", "delta"))
        num_enc = int(cfg.get("num_encoder_layers", 4))
        num_dec = int(cfg.get("num_decoder_layers", 4))
        num_cvae = int(cfg.get("num_cvae_layers", 4))
        dropout = float(cfg.get("dropout", 0.1))
        dual_view = bool(cfg.get("dual_view", False))
        model = ACTPlus(
            obs_horizon=2, chunk_size=16, d_model=256, nhead=8,
            num_encoder_layers=num_enc, num_decoder_layers=num_dec, num_cvae_layers=num_cvae,
            dim_feedforward=1024, latent_dim=32, dropout=dropout, pretrained=False,
            use_groupnorm=use_gn, dual_view=dual_view,
        ).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        return ACTPlusPolicy(
            model, ckpt["normalization"], device=device,
            temporal_ensemble=args.temporal_ensemble,
            ensemble_k=args.ensemble_k,
            exec_steps=args.exec_steps,
            action_mode=act_mode,
        )
    if args.policy_type == "diffusion":
        from src.models.diffusion_policy import DiffusionPushTInference, DiffusionPushTPolicy

        model = DiffusionPushTPolicy(
            obs_horizon=2, pred_horizon=16, keypoint_channels=64,
            num_train_timesteps=100, num_inference_steps=args.ddim_steps,
            pretrained=False,
        ).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        return DiffusionPushTInference(
            model, device=device, exec_steps=args.exec_steps, seed=int(ckpt.get("seed", 0)),
        )
    raise ValueError(f"Unknown policy_type: {args.policy_type}")


def render_dual_rgb(env: CalibratedPandaPushT, title: str, step: int, coverage: float, goal_streak: int, phase: str) -> np.ndarray:
    width, height = 964, 600
    canvas = np.full((height, width, 3), (244, 246, 245), dtype=np.uint8)
    canvas[32:512, :480] = env.camera("pusht_demo_top", 480, 480)
    canvas[32:512, 484:] = env.camera("pusht_demo_side", 480, 480)
    bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    for text, pos, scale in (
        ("Top camera", (12, 23), 0.55),
        ("Side camera", (496, 23), 0.55),
        (title, (12, 535), 0.48),
        (f"Coverage {coverage:.1%} | Goal 90% | Hold {min(goal_streak, 10)}/10 | Step {step} | {phase}", (12, 560), 0.46),
        (f"Projection={env.proj_mode} | Servo={env.servo_mode} | Auto lift OFF", (12, 585), 0.43),
    ):
        cv2.putText(bgr, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (51, 55, 58), 1, cv2.LINE_AA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-type", choices=("act_plus", "diffusion"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--proj-mode", choices=("original", "aligned"), default="aligned")
    parser.add_argument("--servo-mode", choices=("original", "calibrated"), default="calibrated")
    parser.add_argument("--temporal-ensemble", action="store_true")
    parser.add_argument("--ensemble-k", type=float, default=0.05)
    parser.add_argument("--exec-steps", type=int, default=4)
    parser.add_argument("--ddim-steps", type=int, default=16)
    parser.add_argument("--seed-split", choices=("dev", "test"), default="test")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--video-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--label", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--trace-gz", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    policy = load_policy(args, device)

    if args.seeds:
        seeds = list(args.seeds)
    elif args.seed_split == "dev":
        seeds = list(range(750000, 750010))
    else:
        seed_summary_path = next(
            (p for p in (ROOT.parent / "evidence" / "baseline" / "seed33_summary.json", ROOT.parent / "PJ7_Task5" / "evidence" / "robot" / "seed33_summary.json") if p.exists()),
            ROOT.parent / "evidence" / "baseline" / "seed33_summary.json",
        )
        seeds = json.loads(seed_summary_path.read_text(encoding="utf-8"))["test_seeds"]

    video_set = set(int(s) for s in args.video_seeds)
    if args.video_dir is not None:
        args.video_dir.mkdir(parents=True, exist_ok=True)

    env = CalibratedPandaPushT(
        offscreen=bool(video_set),
        success_coverage=0.90,
        view="dual",
        proj_mode=args.proj_mode,
        servo_mode=args.servo_mode,
    )

    rows = []
    started = time.perf_counter()
    try:
        for seed in seeds:
            scene = rp.scene_for(seed)
            env.reset_scene(scene)
            policy.reset()
            use_dual = bool(getattr(policy, "dual_view", False))
            first_rgb = env.projected_dual_rgb() if use_dual else env.projected_rgb()
            img_hist = deque([first_rgb.copy() for _ in range(2)], maxlen=2)
            pos_hist = deque([rp.xy_to_board(env.tip_pos()[:2]).astype(np.float32) for _ in range(2)], maxlen=2)
            start_pos, start_rot = env.block_pose()
            initial_state = {
                "tip_xyz": env.tip_pos().tolist(),
                "block_xyz": start_pos.tolist(),
                "block_rotation": start_rot.tolist(),
                "sampled_yaw": float(scene.yaw),
            }

            writer = None
            if args.video_dir is not None and seed in video_set:
                writer = imageio.get_writer(
                    args.video_dir / f"panda_{args.label or args.policy_type}_{seed}.mp4",
                    fps=10, codec="libx264", pixelformat="yuv420p", macro_block_size=16,
                )
                writer.append_data(render_dual_rgb(env, args.label or args.policy_type, 0, env.coverage(), 0, "Ready"))

            trace = []
            goal_streak = 0
            try:
                for step in range(1, args.steps + 1):
                    imgs_np = np.stack(list(img_hist), axis=0)
                    pos_np = np.stack(list(pos_hist), axis=0)
                    uv = np.asarray(policy.act(imgs_np, pos_np), dtype=np.float32)
                    target_xy = env.execute_xy(rp.board_to_xy(uv))
                    cov = float(env.coverage())
                    goal_streak = goal_streak + 1 if cov >= 0.90 else 0
                    tip_now = env.tip_pos()
                    blk_pos, blk_rot = env.block_pose()
                    img_hist.append((env.projected_dual_rgb() if use_dual else env.projected_rgb()).copy())
                    pos_hist.append(rp.xy_to_board(tip_now[:2]).astype(np.float32))
                    trace.append({
                        "step": step,
                        "action_board": uv.tolist(),
                        "target_xy": target_xy.tolist(),
                        "tip_xyz": tip_now.tolist(),
                        "block_xyz": blk_pos.tolist(),
                        "block_yaw": float(np.arctan2(blk_rot[1, 0], blk_rot[0, 0])),
                        "coverage": cov,
                        "contact_samples": int(env.contact_substep_samples),
                    })
                    if writer is not None:
                        writer.append_data(render_dual_rgb(
                            env, args.label or args.policy_type, step, cov, goal_streak,
                            "Goal hold >=90%" if goal_streak >= 10 else "Pushing",
                        ))
            finally:
                if writer is not None:
                    writer.close()

            coverages = [t["coverage"] for t in trace]
            targets = np.array([t["target_xy"] for t in trace])
            tips = np.array([t["tip_xyz"][:2] for t in trace])
            track_err_mm = float(np.linalg.norm(targets - tips, axis=1).mean() * 1000.0)
            row = {
                "seed": int(seed),
                "initial_state": initial_state,
                "steps": len(trace),
                "hold90": coverage_metrics(coverages, 0.90, 10),
                "hold95": coverage_metrics(coverages, 0.95, 10),
                "ever_gt87": max(coverages) > 0.87,
                "max_coverage": float(max(coverages)),
                "final_coverage": float(coverages[-1]),
                "category": classify_episode(coverages, 0.90, 10),
                "mean_track_err_mm": track_err_mm,
                "contact_samples": int(env.contact_substep_samples),
                "trace": trace,
            }
            rows.append(row)
            print(json.dumps({
                "seed": seed,
                "max_cov": round(row["max_coverage"], 3),
                "final_cov": round(row["final_coverage"], 3),
                "hold90": row["hold90"]["success"],
                "final_hold90": row["hold90"]["final_hold_success"],
                "track_err_mm": round(track_err_mm, 2),
            }), flush=True)
    finally:
        env.close()

    elapsed = time.perf_counter() - started
    summary = summarize_rows(rows, elapsed_seconds=elapsed)
    summary["mean_track_err_mm"] = float(np.mean([r["mean_track_err_mm"] for r in rows]))
    summary["proj_mode"] = args.proj_mode
    summary["servo_mode"] = args.servo_mode
    summary["policy_type"] = args.policy_type
    summary["checkpoint"] = str(args.checkpoint)
    summary["temporal_ensemble"] = args.temporal_ensemble
    summary["exec_steps"] = args.exec_steps

    args.trace_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.trace_gz, "wt", encoding="utf-8") as gz:
        for r in rows:
            gz.write(json.dumps(r) + "\n")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
