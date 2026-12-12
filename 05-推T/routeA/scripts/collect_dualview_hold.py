"""Generate 2,000 dual-view stationary hold samples (cov >= 0.960) with close post-push and nearby agent poses."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import List

import gymnasium as gym
import gym_pusht  # noqa: F401
from gym_pusht.envs.pusht import pymunk_to_shapely
import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import extract_dual_views
from src.state_mpc_teacher import _set_clean, compute_goal_geom, compute_state_coverage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--min-cov", type=float, default=0.960)
    parser.add_argument("--brake-fraction", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=44000)
    parser.add_argument("--obs-res", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "dualview_hold960")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        observation_width=args.obs_res,
        observation_height=args.obs_res,
        disable_env_checker=True,
    ).unwrapped
    env.reset(seed=args.seed)
    goal_geom = compute_goal_geom(env)

    frames_list: List[np.ndarray] = []
    states_list: List[np.ndarray] = []
    actions_list: List[np.ndarray] = []
    covs_list: List[float] = []
    lengths_list: List[int] = []
    brake_episodes = 0
    started = time.perf_counter()

    try:
        while len(lengths_list) < args.num_samples:
            bx = 256.0 + float(rng.uniform(-6.5, 6.5))
            by = 256.0 + float(rng.uniform(-6.5, 6.5))
            ang = float(math.pi / 4.0 + rng.uniform(-0.09, 0.09))
            _set_clean(env, [460.0, 460.0, bx, by, ang])
            bg = unary_union(pymunk_to_shapely(env.block, env.block.shapes))
            if bg.geom_type != "Polygon":
                bg = bg.buffer(0.1)
            cov = compute_state_coverage(env, goal_geom)
            if cov < args.min_cov:
                continue

            # 60% close post-push positions (dist in [16.5, 34.0]), 40% nearby free positions ([34.0, 95.0])
            close_mode = float(rng.random()) < 0.60
            placed = False
            for _ in range(25):
                if close_mode:
                    ext = bg.exterior
                    pt = ext.interpolate(float(rng.uniform(0.0, float(ext.length))))
                    dist_target = float(rng.uniform(16.5, 34.0))
                    th = float(rng.uniform(-math.pi, math.pi))
                    ax = float(np.clip(pt.x + dist_target * math.cos(th), 48.0, 464.0))
                    ay = float(np.clip(pt.y + dist_target * math.sin(th), 48.0, 464.0))
                    d = float(bg.distance(Point(ax, ay)))
                    if 16.5 <= d <= 34.0:
                        placed = True
                        break
                else:
                    r = float(rng.uniform(34.0, 95.0))
                    th = float(rng.uniform(-math.pi, math.pi))
                    ax = float(np.clip(bx + r * math.cos(th), 48.0, 464.0))
                    ay = float(np.clip(by + r * math.sin(th), 48.0, 464.0))
                    if float(bg.distance(Point(ax, ay))) >= 16.5:
                        placed = True
                        break
            if not placed:
                continue

            _set_clean(env, [ax, ay, bx, by, ang])
            cov_final = compute_state_coverage(env, goal_geom)
            if cov_final < args.min_cov:
                continue
            obs1 = env.get_obs()
            dual1_hwc = extract_dual_views(obs1["pixels"])
            frame1 = np.ascontiguousarray(dual1_hwc.transpose(2, 0, 1))
            state1 = np.asarray(obs1["agent_pos"], dtype=np.float32).copy()

            prior_placed = False
            ax0, ay0 = 0.0, 0.0
            if args.brake_fraction > 0.0 and float(rng.random()) < args.brake_fraction:
                for _ in range(25):
                    step_d = float(rng.uniform(3.0, 16.0))
                    phi = float(rng.uniform(-math.pi, math.pi))
                    cand_x = float(ax + step_d * math.cos(phi))
                    cand_y = float(ay + step_d * math.sin(phi))
                    if not (48.0 <= cand_x <= 464.0 and 48.0 <= cand_y <= 464.0):
                        continue
                    if float(bg.distance(Point(cand_x, cand_y))) < 16.5:
                        continue
                    if float(bg.distance(Point(0.5 * (cand_x + ax), 0.5 * (cand_y + ay)))) < 16.5:
                        continue
                    ax0, ay0 = cand_x, cand_y
                    prior_placed = True
                    break

            if prior_placed:
                _set_clean(env, [ax0, ay0, bx, by, ang])
                obs0 = env.get_obs()
                dual0_hwc = extract_dual_views(obs0["pixels"])
                frame0 = np.ascontiguousarray(dual0_hwc.transpose(2, 0, 1))
                state0 = np.asarray(obs0["agent_pos"], dtype=np.float32).copy()
                frames_list.extend([frame0, frame1])
                states_list.extend([state0, state1])
                actions_list.extend([state1.copy(), state1.copy()])
                covs_list.extend([cov_final, cov_final])
                lengths_list.append(2)
                brake_episodes += 1
            else:
                frames_list.append(frame1)
                states_list.append(state1)
                actions_list.append(state1.copy())
                covs_list.append(cov_final)
                lengths_list.append(1)

            if len(lengths_list) % 500 == 0:
                print(json.dumps({"samples": len(lengths_list), "frames": len(frames_list), "brake_episodes": brake_episodes, "elapsed_s": round(time.perf_counter() - started, 1)}), flush=True)
    finally:
        env.close()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_arr = np.stack(frames_list, axis=0).astype(np.uint8)
    states_arr = np.stack(states_list, axis=0).astype(np.float32)
    actions_arr = np.stack(actions_list, axis=0).astype(np.float32)
    covs_arr = np.asarray(covs_list, dtype=np.float32)
    lengths_arr = np.asarray(lengths_list, dtype=np.int32)
    assert int(lengths_arr.sum()) == len(frames_arr), "lengths sum mismatch"

    np.save(out_dir / "frames.npy", frames_arr)
    np.save(out_dir / "states.npy", states_arr)
    np.save(out_dir / "actions.npy", actions_arr)
    np.save(out_dir / "coverages.npy", covs_arr)
    np.save(out_dir / "lengths.npy", lengths_arr)

    meta = {
        "num_samples": int(len(lengths_arr)),
        "brake_episodes": int(brake_episodes),
        "total_frames": int(len(frames_arr)),
        "min_cov": float(covs_arr.min()),
        "median_cov": float(np.median(covs_arr)),
        "frames_bytes": int(frames_arr.nbytes),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("COLLECT_HOLD_DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
