"""Collect paired neural recovery outcomes from fresh exact-reset training scenes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from evaluate import Policy, STEPS, state, yaw
from mixture import inputs

NAMES = ("ensemble", "fast", "gru", "wide_step")
TRAIN_START = {150: 871000, 210: 872000}


def make_options(runs):
    mlp = runs / "mlp_mixture/step_012000.pt"
    gru = runs / "gru_mixture/step_012000.pt"
    stop = runs / "stop/stop.pt"
    fast_mlp = runs / "recovery/fast_mlp/step_003000.pt"
    fast_gru = runs / "recovery/fast_gru/step_003000.pt"
    paths = (mlp, gru, stop, fast_mlp, fast_gru)
    digests = {p.relative_to(runs).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}
    options = (
        Policy(mlp, 2, stop_checkpoint=stop, second_checkpoint=gru),
        Policy(fast_mlp, 2, stop_checkpoint=stop, second_checkpoint=fast_gru),
        Policy(gru, 2, stop_checkpoint=stop),
        Policy(mlp, 2, stop_checkpoint=stop, second_checkpoint=gru, gain=1.2),
    )
    return options, digests


def router_features(pose, budget):
    return np.append(inputs(np.stack((pose, pose)))[-1, :10], budget / 150.).astype(np.float32)


def score_recovery(env, policy, seed, budget):
    policy.reset(seed)
    coverage = []
    for _ in range(budget):
        xyz, rot = env.block_pose()
        env.execute_xy(policy.action(env, state(env.tip_pos(), xyz, yaw(rot))))
        coverage.append(float(env.coverage()))
    if not np.isfinite(coverage).all() or min(coverage) < 0. or max(coverage) > 1.:
        raise ValueError(f"Invalid simulated coverage for {seed}.")
    return {"floor": min(coverage[-10:]), "last": coverage[-1], "peak": max(coverage)}


def collect(args, make_simulators, intervention, LocalPreview):
    env, fork, rp = make_simulators()
    copier = LocalPreview(fork)
    policy, digests = make_options(args.runs)
    opener_path = args.runs / "directional/step_007000.pt"
    opener = Policy(opener_path, 2)
    opener_sha = sha256(opener_path.read_bytes()).hexdigest()
    budget = STEPS - args.boundary
    out = args.runs / "router/rollouts"
    out.mkdir(parents=True, exist_ok=True)
    start = TRAIN_START[args.boundary]
    try:
        for index in range(args.shard, args.count, args.shards):
            seed = start + index
            path = out / f"{args.boundary}-{seed}.json"
            if path.exists():
                continue
            env.reset_scene(rp.scene_for(seed))
            xyz, rotation = (x.copy() for x in env.block_pose())
            opener.reset(seed)
            for _ in range(args.boundary):
                p, m = env.block_pose()
                env.execute_xy(opener.action(env, state(env.tip_pos(), p, yaw(m))))
            p, m = env.block_pose()
            last = {"block_xyz": p.tolist(), "coverage": float(env.coverage())}
            event = intervention(env, rp, xyz, rotation, range(args.boundary))
            record = {"seed": seed, "boundary": args.boundary, "models": digests, "opener": opener_sha}
            if event is not None:
                event.apply(env, last)
                pose = state(env.tip_pos(), xyz, yaw(rotation))
                results = {}
                for name, candidate in zip(NAMES, policy):
                    copier.sync_fork(env)
                    results[name] = score_recovery(fork, candidate, seed, budget)
                record.update(features=router_features(pose, budget).tolist(), outcomes=results)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
            tmp.replace(path)
            print(args.boundary, seed, "valid" if event else "outside_protocol", flush=True)
    finally:
        env.close()
        fork.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--simulator-package", type=Path, required=True)
    parser.add_argument("--boundary", type=int, choices=tuple(TRAIN_START), required=True)
    parser.add_argument("--count", type=int, default=96, choices=range(12, 201), metavar="12..200")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Invalid shard.")
    torch.set_num_threads(1)
    sys.path.insert(0, str(args.simulator_package.resolve() / "code"))
    from disturbance_portfolio import intervention
    from run_precision import make_simulators
    from simulation_state import LocalPreview

    collect(args, make_simulators, intervention, LocalPreview)
