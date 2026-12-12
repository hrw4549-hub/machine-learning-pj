"""Collect Handoff-DAgger recovery segments: run Round-0 dual-view student then hand off to StateMPCTeacher."""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

import gymnasium as gym
import gym_pusht  # noqa: F401
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import extract_dual_views
from src.eval_common import classify_episode, coverage_metrics
from src.models.act_plus import ACTPlus, ACTPlusPolicy
from src.state_mpc_teacher import StateMPCTeacher, compute_goal_geom, compute_state_coverage


def load_dualview_student(checkpoint: Path, exec_steps: int, device: torch.device) -> ACTPlusPolicy:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    model = ACTPlus(
        obs_horizon=2,
        chunk_size=16,
        d_model=256,
        nhead=8,
        num_encoder_layers=int(cfg.get("num_encoder_layers", 4)),
        num_decoder_layers=int(cfg.get("num_decoder_layers", 4)),
        num_cvae_layers=int(cfg.get("num_cvae_layers", 4)),
        dim_feedforward=1024,
        latent_dim=32,
        dropout=float(cfg.get("dropout", 0.1)),
        pretrained=False,
        use_groupnorm=bool(cfg.get("use_groupnorm", False)),
        dual_view=True,
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    return ACTPlusPolicy(
        model,
        ckpt["normalization"],
        device=device,
        temporal_ensemble=False,
        exec_steps=exec_steps,
        action_mode=str(cfg.get("action_mode", "absolute")),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-ckpt", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=210000)
    parser.add_argument("--num-seeds", type=int, default=300)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--exec-steps", type=int, default=4)
    parser.add_argument("--student-noise-std", type=float, default=2.5)
    parser.add_argument("--hold-steps", type=int, default=25)
    parser.add_argument("--hold-cov", type=float, default=0.960)
    parser.add_argument("--drop-trigger", action="store_true")
    parser.add_argument("--drop-delta", type=float, default=0.035)
    parser.add_argument("--hard-wrap-prob", type=float, default=0.0)
    parser.add_argument("--obs-res", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "dagger_round1_300")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from scripts.collect_wrap_recovery_demos import sample_targeted_pose

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    student = load_dualview_student(args.student_ckpt, exec_steps=args.exec_steps, device=device)
    teacher = StateMPCTeacher(hold_target_cov=max(args.hold_cov + 0.008, 0.968))
    rng = np.random.default_rng(args.seed_start)

    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        observation_width=args.obs_res,
        observation_height=args.obs_res,
        disable_env_checker=True,
    ).unwrapped
    env.reset(seed=args.seed_start)
    goal_geom = compute_goal_geom(env)

    frames_chunks: List[np.ndarray] = []
    states_chunks: List[np.ndarray] = []
    acts_chunks: List[np.ndarray] = []
    covs_chunks: List[np.ndarray] = []
    lengths: List[int] = []
    ep_meta: List[Dict[str, object]] = []
    started = time.perf_counter()

    try:
        for idx in range(args.num_seeds):
            seed = args.seed_start + idx
            obs, _ = env.reset(seed=seed)
            if args.hard_wrap_prob > 0.0 and float(rng.random()) < args.hard_wrap_prob:
                if sample_targeted_pose(env, rng):
                    obs = env.get_obs()
            student.reset()
            teacher.reset()
            cov = compute_state_coverage(env, goal_geom)

            first_dual = extract_dual_views(obs["pixels"])
            img_hist = deque([first_dual.copy(), first_dual.copy()], maxlen=2)
            pos_hist = deque([np.asarray(obs["agent_pos"], dtype=np.float32).copy() for _ in range(2)], maxlen=2)

            random_handoff = int(rng.integers(25, 141)) if (seed % 2 == 0) else None
            plateau_streak = 0
            in_teacher_phase = False
            handoff_step = None
            hold_streak = 0
            max_cov_seen = cov

            rec_frames: List[np.ndarray] = []
            rec_states: List[np.ndarray] = []
            rec_acts: List[np.ndarray] = []
            rec_covs: List[float] = []

            for step in range(1, args.max_steps + 1):
                if not in_teacher_phase:
                    trigger = (
                        (random_handoff is not None and step >= random_handoff)
                        or (step >= 45 and cov <= 0.001)
                        or (step == 140 and cov < 0.955)
                        or (plateau_streak >= 25)
                        or (args.drop_trigger and max_cov_seen >= 0.90 and cov <= max_cov_seen - args.drop_delta)
                    )
                    if trigger:
                        in_teacher_phase = True
                        handoff_step = step
                        teacher.reset()

                if not in_teacher_phase:
                    imgs_np = np.stack(list(img_hist), axis=0)
                    pos_np = np.stack(list(pos_hist), axis=0)
                    act = np.asarray(student.act(imgs_np, pos_np), dtype=np.float32)
                    if args.student_noise_std > 0.0:
                        act = act + rng.normal(0.0, args.student_noise_std, size=2).astype(np.float32)
                    act = np.clip(act, 24.0, 488.0)

                    obs, _, _, _, info = env.step(act)
                    cov = float(info["coverage"]) if "coverage" in info else compute_state_coverage(env, goal_geom)
                    max_cov_seen = max(max_cov_seen, cov)
                    if 0.85 <= cov < 0.955:
                        plateau_streak += 1
                    else:
                        plateau_streak = 0
                    img_hist.append(extract_dual_views(obs["pixels"]))
                    pos_hist.append(np.asarray(obs["agent_pos"], dtype=np.float32).copy())
                else:
                    dual_hwc = extract_dual_views(obs["pixels"])
                    rec_frames.append(np.ascontiguousarray(dual_hwc.transpose(2, 0, 1)))
                    rec_states.append(np.asarray(obs["agent_pos"], dtype=np.float32).copy())

                    target_uv = teacher.act(env, cov)
                    rec_acts.append(target_uv)

                    obs, _, _, _, info = env.step(target_uv)
                    cov = float(info["coverage"]) if "coverage" in info else compute_state_coverage(env, goal_geom)
                    rec_covs.append(cov)

                    hold_streak = hold_streak + 1 if cov >= args.hold_cov else 0
                    if hold_streak >= args.hold_steps:
                        break

            if len(rec_acts) >= 20:
                hold95 = coverage_metrics(rec_covs, 0.95, 10)
                cat = classify_episode(rec_covs, 0.90, 10)
                if bool(hold95["final_hold_success"]) and cat == "held_at_end" and rec_covs[-1] >= args.hold_cov:
                    frames_chunks.append(np.stack(rec_frames, axis=0).astype(np.uint8))
                    states_chunks.append(np.stack(rec_states, axis=0).astype(np.float32))
                    acts_chunks.append(np.stack(rec_acts, axis=0).astype(np.float32))
                    covs_chunks.append(np.asarray(rec_covs, dtype=np.float32))
                    lengths.append(len(rec_acts))
                    ep_meta.append({
                        "seed": int(seed),
                        "handoff_step": int(handoff_step),
                        "length": int(len(rec_acts)),
                        "final_cov": float(rec_covs[-1]),
                    })

            if (idx + 1) % 50 == 0 or (idx + 1) == args.num_seeds:
                print(
                    json.dumps({
                        "progress": f"{idx + 1}/{args.num_seeds}",
                        "accepted": len(lengths),
                        "frames": int(sum(lengths)),
                        "elapsed_s": round(time.perf_counter() - started, 1),
                    }),
                    flush=True,
                )
    finally:
        teacher.close()
        env.close()

    if not lengths:
        raise RuntimeError("No valid Handoff-DAgger trajectories collected")

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_frames = np.concatenate(frames_chunks, axis=0)
    all_states = np.concatenate(states_chunks, axis=0)
    all_acts = np.concatenate(acts_chunks, axis=0)
    all_covs = np.concatenate(covs_chunks, axis=0)
    lengths_arr = np.asarray(lengths, dtype=np.int32)

    np.save(out_dir / "frames.npy", all_frames)
    np.save(out_dir / "states.npy", all_states)
    np.save(out_dir / "actions.npy", all_acts)
    np.save(out_dir / "coverages.npy", all_covs)
    np.save(out_dir / "lengths.npy", lengths_arr)

    meta = {
        "student_ckpt": str(args.student_ckpt),
        "teacher": "StateMPCTeacher",
        "num_seeds": int(args.num_seeds),
        "accepted_episodes": int(len(lengths)),
        "total_frames": int(len(all_acts)),
        "mean_len": float(np.mean(lengths_arr)),
        "mean_final_cov": float(np.mean([m["final_cov"] for m in ep_meta])),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("COLLECT_DAGGER_DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
