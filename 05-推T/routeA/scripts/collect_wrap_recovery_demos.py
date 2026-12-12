"""Collect targeted wrap-around & top-wall rescue dual-view demos from StateMPCTeacher."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List, Tuple

import gymnasium as gym
import gym_pusht  # noqa: F401
from gym_pusht.envs.pusht import pymunk_to_shapely
import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import extract_dual_views
from src.eval_common import classify_episode, coverage_metrics
from src.state_mpc_teacher import StateMPCTeacher, _set_clean, compute_goal_geom, compute_state_coverage


FORBIDDEN_SEEDS = (
    set(range(750000, 750010))
    | set(range(753000, 753020))
    | set(range(754000, 754030))
    | set(range(910000, 910050))
)


def sample_targeted_pose(env, rng: np.random.Generator) -> bool:
    """Reset env into bottom-agent/top-block wrap-around (55%) or off-center outer-ring rescue (45%)."""
    mode_wrap = float(rng.random()) < 0.55
    for _ in range(30):
        if mode_wrap:
            bx = float(rng.uniform(140.0, 370.0))
            by = float(rng.uniform(135.0, 225.0))
            ang = float(rng.uniform(-math.pi, math.pi))
            ax = float(rng.uniform(180.0, 320.0))
            ay = float(rng.uniform(360.0, 445.0))
        else:
            zone = int(rng.integers(0, 3))
            if zone == 0:
                bx = float(rng.uniform(130.0, 380.0))
                by = float(rng.uniform(95.0, 165.0))
            elif zone == 1:
                bx = float(rng.uniform(95.0, 165.0))
                by = float(rng.uniform(130.0, 380.0))
            else:
                bx = float(rng.uniform(345.0, 415.0))
                by = float(rng.uniform(130.0, 380.0))
            ang = float(rng.uniform(-math.pi, math.pi))
            r = float(rng.uniform(40.0, 130.0))
            th = float(rng.uniform(-math.pi, math.pi))
            ax = float(np.clip(bx + r * math.cos(th), 48.0, 464.0))
            ay = float(np.clip(by + r * math.sin(th), 48.0, 464.0))

        _set_clean(env, [470.0, 470.0, bx, by, ang])
        bg = unary_union(pymunk_to_shapely(env.block, env.block.shapes))
        if bg.geom_type != "Polygon":
            bg = bg.buffer(0.1)
        if float(bg.distance(Point(ax, ay))) >= 28.0:
            _set_clean(env, [ax, ay, bx, by, ang])
            return True
    return False


def _collect_shard(task: Tuple[int, List[int], str, int, int, float, int]) -> Tuple[int, int, str, List[Dict[str, object]]]:
    chunk_id, seeds, shard_dir_str, max_steps, hold_steps, hold_cov, obs_res = task
    shard_dir = Path(shard_dir_str)
    shard_dir.mkdir(parents=True, exist_ok=True)

    teacher = StateMPCTeacher(hold_target_cov=max(hold_cov + 0.008, 0.968))
    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        observation_width=obs_res,
        observation_height=obs_res,
        disable_env_checker=True,
    ).unwrapped
    env.reset(seed=int(seeds[0]))
    goal_geom = compute_goal_geom(env)

    frames_chunks: List[np.ndarray] = []
    states_chunks: List[np.ndarray] = []
    acts_chunks: List[np.ndarray] = []
    covs_chunks: List[np.ndarray] = []
    lengths: List[int] = []
    ep_meta: List[Dict[str, object]] = []

    try:
        for seed in seeds:
            rng = np.random.default_rng(int(seed))
            env.reset(seed=int(seed))
            if not sample_targeted_pose(env, rng):
                continue
            obs = env.get_obs()
            teacher.reset()
            cov = compute_state_coverage(env, goal_geom)

            ep_frames: List[np.ndarray] = []
            ep_states: List[np.ndarray] = []
            ep_acts: List[np.ndarray] = []
            ep_covs: List[float] = []
            hold_streak = 0

            for _ in range(max_steps):
                dual_hwc = extract_dual_views(obs["pixels"])
                ep_frames.append(np.ascontiguousarray(dual_hwc.transpose(2, 0, 1)))
                ep_states.append(np.asarray(obs["agent_pos"], dtype=np.float32).copy())

                target_uv = teacher.act(env, cov)
                ep_acts.append(target_uv)

                obs, _, _, _, info = env.step(target_uv)
                cov = float(info["coverage"]) if "coverage" in info else compute_state_coverage(env, goal_geom)
                ep_covs.append(cov)

                hold_streak = hold_streak + 1 if cov >= hold_cov else 0
                if hold_streak >= hold_steps:
                    break

            hold95 = coverage_metrics(ep_covs, 0.95, 10)
            cat = classify_episode(ep_covs, 0.90, 10)
            max_cov = float(max(ep_covs))
            final_cov = float(ep_covs[-1])
            if (
                bool(hold95["final_hold_success"])
                and cat == "held_at_end"
                and final_cov >= hold_cov
                and (max_cov - final_cov) <= 0.020
            ):
                frames_chunks.append(np.stack(ep_frames, axis=0).astype(np.uint8))
                states_chunks.append(np.stack(ep_states, axis=0).astype(np.float32))
                acts_chunks.append(np.stack(ep_acts, axis=0).astype(np.float32))
                covs_chunks.append(np.asarray(ep_covs, dtype=np.float32))
                lengths.append(len(ep_acts))
                ep_meta.append({
                    "seed": int(seed),
                    "length": int(len(ep_acts)),
                    "max_cov": max_cov,
                    "final_cov": final_cov,
                })
    finally:
        teacher.close()
        env.close()

    shard_file = shard_dir / f"shard_{chunk_id:04d}.npz"
    if lengths:
        np.savez(
            shard_file,
            frames=np.concatenate(frames_chunks, axis=0),
            states=np.concatenate(states_chunks, axis=0),
            actions=np.concatenate(acts_chunks, axis=0),
            coverages=np.concatenate(covs_chunks, axis=0),
            lengths=np.asarray(lengths, dtype=np.int32),
        )
    return chunk_id, len(seeds), str(shard_file) if lengths else "", ep_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=230000)
    parser.add_argument("--max-seeds", type=int, default=650)
    parser.add_argument("--target-episodes", type=int, default=400)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=25)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--hold-steps", type=int, default=25)
    parser.add_argument("--hold-cov", type=float, default=0.960)
    parser.add_argument("--obs-res", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "teacher_wrap_recovery_400")
    args = parser.parse_args()

    dev_seeds_path = next(
        (p for p in (
            ROOT.parent / "evidence" / "baseline" / "development_seeds.json",
            ROOT.parent / "PJ7_Task5" / "evidence" / "2d" / "development_seeds.json",
        ) if p.is_file()),
        None,
    )
    dev_seeds = set(json.loads(dev_seeds_path.read_text(encoding="utf-8"))["seeds"]) if dev_seeds_path else set(range(10000, 10020))
    forbidden = FORBIDDEN_SEEDS | dev_seeds
    candidate_seeds = list(range(args.seed_start, args.seed_start + args.max_seeds))
    assert not forbidden.intersection(candidate_seeds)

    out_dir = args.output_dir.resolve()
    shard_dir = out_dir / "_shards"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for chunk_id, start in enumerate(range(0, len(candidate_seeds), args.chunk_size)):
        sub_seeds = candidate_seeds[start : start + args.chunk_size]
        tasks.append((chunk_id, sub_seeds, str(shard_dir), args.max_steps, args.hold_steps, args.hold_cov, args.obs_res))

    started = time.perf_counter()
    accepted_shards: List[Tuple[str, List[Dict[str, object]]]] = []
    total_attempted = 0
    total_accepted = 0

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=max(1, args.workers)) as pool:
        for _, n_att, shard_path, ep_meta in pool.imap_unordered(_collect_shard, tasks):
            total_attempted += n_att
            if shard_path and ep_meta:
                accepted_shards.append((shard_path, ep_meta))
                total_accepted += len(ep_meta)
            print(
                json.dumps({
                    "attempted": total_attempted,
                    "accepted": total_accepted,
                    "elapsed_s": round(time.perf_counter() - started, 1),
                }),
                flush=True,
            )
            if total_accepted >= args.target_episodes:
                pool.terminate()
                break

    if total_accepted == 0:
        raise RuntimeError("No valid wrap-recovery episodes collected")

    keep_plan = []
    kept_eps = 0
    total_frames = 0
    all_states_list, all_acts_list, all_covs_list, all_lengths_list = [], [], [], []
    final_ep_meta = []

    for shard_path, ep_meta in accepted_shards:
        need = args.target_episodes - kept_eps
        if need <= 0:
            break
        take_eps = ep_meta[:need]
        take_frames = sum(int(m["length"]) for m in take_eps)
        with np.load(shard_path, allow_pickle=False) as arc:
            all_states_list.append(arc["states"][:take_frames])
            all_acts_list.append(arc["actions"][:take_frames])
            all_covs_list.append(arc["coverages"][:take_frames])
            all_lengths_list.append(arc["lengths"][: len(take_eps)])
        keep_plan.append((shard_path, take_frames))
        kept_eps += len(take_eps)
        total_frames += take_frames
        final_ep_meta.extend(take_eps)

    frames_mm = np.lib.format.open_memmap(
        out_dir / "frames.npy", mode="w+", dtype=np.uint8, shape=(total_frames, 6, 96, 96)
    )
    cursor = 0
    for shard_path, take_frames in keep_plan:
        with np.load(shard_path, allow_pickle=False) as arc:
            frames_mm[cursor : cursor + take_frames] = arc["frames"][:take_frames]
        cursor += take_frames
    frames_mm.flush()
    del frames_mm

    np.save(out_dir / "states.npy", np.concatenate(all_states_list, axis=0).astype(np.float32))
    np.save(out_dir / "actions.npy", np.concatenate(all_acts_list, axis=0).astype(np.float32))
    np.save(out_dir / "coverages.npy", np.concatenate(all_covs_list, axis=0).astype(np.float32))
    lengths_arr = np.concatenate(all_lengths_list, axis=0).astype(np.int32)
    np.save(out_dir / "lengths.npy", lengths_arr)
    shutil.rmtree(shard_dir, ignore_errors=True)

    meta = {
        "teacher": "StateMPCTeacher_TargetedWrapRecovery",
        "seed_range": [int(args.seed_start), int(args.seed_start + args.max_seeds - 1)],
        "attempted": int(total_attempted),
        "accepted_episodes": int(kept_eps),
        "total_frames": int(total_frames),
        "mean_episode_len": float(np.mean(lengths_arr)),
        "mean_max_cov": float(np.mean([m["max_cov"] for m in final_ep_meta])),
        "mean_final_cov": float(np.mean([m["final_cov"] for m in final_ep_meta])),
        "frames_bytes": int((out_dir / "frames.npy").stat().st_size),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("COLLECT_WRAP_RECOVERY_DONE", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
