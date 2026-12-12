"""Shared closed-loop 2D Push-T evaluation and metric verification utilities."""
from __future__ import annotations

from collections import deque
import gzip
import json
from pathlib import Path
import time
from typing import Dict, Iterable, List, Optional, Sequence

import gymnasium as gym
import gym_pusht  # noqa: F401
import imageio.v2 as imageio
import numpy as np


def coverage_metrics(coverages: Sequence[float], threshold: float, hold_steps: int = 10) -> Dict[str, object]:
    streak = 0
    longest = 0
    completion = None
    for step, cov in enumerate(coverages, start=1):
        streak = streak + 1 if cov >= threshold else 0
        if streak > longest:
            longest = streak
        if completion is None and streak >= hold_steps:
            completion = step
    return {
        "success": completion is not None,
        "completion_steps": completion,
        "longest_streak": longest,
        "final_streak": streak,
        "final_hold_success": streak >= hold_steps,
    }


def classify_episode(coverages: Sequence[float], threshold: float = 0.90, hold_steps: int = 10) -> str:
    m = coverage_metrics(coverages, threshold, hold_steps)
    if m["final_hold_success"]:
        return "held_at_end"
    if m["success"]:
        return "held_then_lost"
    if max(coverages) >= threshold:
        return "reached_not_held"
    return "never_reached"


def summarize_rows(rows: List[Dict[str, object]], elapsed_seconds: float = 0.0) -> Dict[str, object]:
    n = len(rows)
    h90_steps = [r["hold90"]["completion_steps"] for r in rows if r["hold90"]["success"]]
    return {
        "episodes": n,
        "hold90_successes": sum(1 for r in rows if r["hold90"]["success"]),
        "hold95_successes": sum(1 for r in rows if r["hold95"]["success"]),
        "final_hold90_successes": sum(1 for r in rows if r["hold90"]["final_hold_success"]),
        "final_hold95_successes": sum(1 for r in rows if r["hold95"]["final_hold_success"]),
        "ever_gt87_successes": sum(1 for r in rows if r["max_coverage"] > 0.87),
        "mean_max_coverage": float(np.mean([r["max_coverage"] for r in rows])),
        "mean_final_coverage": float(np.mean([r["final_coverage"] for r in rows])),
        "mean_completion_steps_90": float(np.mean(h90_steps)) if h90_steps else None,
        "categories": {
            cat: sum(1 for r in rows if r.get("category") == cat)
            for cat in ("held_at_end", "held_then_lost", "reached_not_held", "never_reached")
        },
        "elapsed_seconds": float(elapsed_seconds),
    }


def evaluate_2d_policy(
    policy,
    seeds: Sequence[int],
    obs_horizon: int = 2,
    max_steps: int = 300,
    output_dir: Optional[Path] = None,
    trace_gz_path: Optional[Path] = None,
    save_video_seeds: Iterable[int] = (),
) -> Dict[str, object]:
    from src.data import extract_dual_views

    dual_view = bool(getattr(policy, "dual_view", False))
    obs_res = 256 if dual_view else 96

    video_set = set(int(s) for s in save_video_seeds)
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        observation_width=obs_res,
        observation_height=obs_res,
        visualization_width=384,
        visualization_height=384,
    ).unwrapped

    rows: List[Dict[str, object]] = []
    started = time.perf_counter()
    try:
        for seed in seeds:
            obs, info = env.reset(seed=int(seed))
            policy.reset()
            first_img = extract_dual_views(obs["pixels"]) if dual_view else obs["pixels"].copy()
            img_hist = deque([first_img.copy() for _ in range(obs_horizon)], maxlen=obs_horizon)
            pos_hist = deque([np.asarray(obs["agent_pos"], dtype=np.float32).copy() for _ in range(obs_horizon)],
                             maxlen=obs_horizon)

            initial_state = {
                "agent_pos": np.asarray(info["pos_agent"], dtype=float).tolist(),
                "block_pose": np.asarray(info["block_pose"], dtype=float).tolist(),
            }
            writer = None
            if output_dir is not None and int(seed) in video_set:
                writer = imageio.get_writer(
                    output_dir / f"2d_scene_{seed}.mp4",
                    fps=10, codec="libx264", pixelformat="yuv420p", macro_block_size=16,
                )
                writer.append_data(env.render())

            trace = []
            try:
                for step in range(1, max_steps + 1):
                    imgs_np = np.stack(list(img_hist), axis=0)  # (To, 96, 96, 3 or 6) uint8
                    pos_np = np.stack(list(pos_hist), axis=0)   # (To, 2) float32
                    action = np.asarray(policy.act(imgs_np, pos_np), dtype=np.float32)
                    action = np.clip(action, 0.0, 512.0)
                    obs, _, _, _, info = env.step(action)
                    cov = float(info["coverage"])
                    if not (np.isfinite(action).all() and np.isfinite(cov)):
                        raise FloatingPointError(f"Non-finite step at seed={seed} step={step}")
                    next_img = extract_dual_views(obs["pixels"]) if dual_view else obs["pixels"].copy()
                    img_hist.append(next_img)
                    pos_hist.append(np.asarray(obs["agent_pos"], dtype=np.float32).copy())
                    trace.append({"step": step, "action": action.tolist(), "coverage": cov})
                    if writer is not None:
                        writer.append_data(env.render())
            finally:
                if writer is not None:
                    writer.close()

            coverages = [t["coverage"] for t in trace]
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
                "trace": trace,
            }
            rows.append(row)
    finally:
        env.close()

    elapsed = time.perf_counter() - started
    summary = summarize_rows(rows, elapsed_seconds=elapsed)
    if trace_gz_path is not None:
        trace_gz_path = Path(trace_gz_path)
        trace_gz_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(trace_gz_path, "wt", encoding="utf-8") as gz:
            for r in rows:
                gz.write(json.dumps(r) + "\n")
    if output_dir is not None:
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
