"""Replay successful neural teacher trajectories on training scenes."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from collect_recovery_options import NAMES, make_options
from evaluate import Policy, STEPS, state, yaw

CLEAN_START = 875000


def trace(env, policy, seed, budget):
    poses, actions, covers = [], [], []
    policy.reset(seed)
    for _ in range(budget):
        xyz, rotation = env.block_pose()
        pose = state(env.tip_pos(), xyz, yaw(rotation))
        poses.append(pose.tolist())
        actions.append(env.execute_xy(policy.action(env, pose)).tolist())
        covers.append(float(env.coverage()))
    return poses, actions, covers


def collect(args, make_simulators, intervention):
    env, fork, rp = make_simulators()
    out = args.runs / "single/demos"
    out.mkdir(parents=True, exist_ok=True)
    options, hashes = make_options(args.runs)
    opener = Policy(args.runs / "directional/step_007000.pt", 2)
    if args.boundary:
        entries = sorted((args.runs / "router/rollouts").glob(f"{args.boundary}-*.json"))
        rows = [json.loads(f.read_text(encoding="utf-8")) for f in entries]
        rows = [r for r in rows if "outcomes" in r and max(v["floor"] for v in r["outcomes"].values()) >= .90]
    else:
        rows = [{"seed": seed} for seed in range(CLEAN_START, CLEAN_START + 64)]
    budget = STEPS - args.boundary
    try:
        for row in rows[args.shard::args.shards]:
            seed = row["seed"]
            path = out / f"{args.boundary}-{seed}.json"
            if path.exists():
                continue
            env.reset_scene(rp.scene_for(seed))
            name = "ensemble"
            if args.boundary:
                if row["models"] != hashes:
                    raise ValueError("Teacher weights differ from their paired outcomes.")
                name = max(NAMES, key=lambda n: (row["outcomes"][n]["floor"] >= .95,
                                                row["outcomes"][n]["floor"] >= .90,
                                                n == "ensemble", row["outcomes"][n]["floor"]))
                xyz, rotation = (a.copy() for a in env.block_pose())
                opener.reset(seed)
                for _ in range(args.boundary):
                    p, m = env.block_pose()
                    env.execute_xy(opener.action(env, state(env.tip_pos(), p, yaw(m))))
                p, _ = env.block_pose()
                event = intervention(env, rp, xyz, rotation, range(args.boundary))
                if event is None:
                    raise ValueError("Archived training reset could not be reproduced.")
                event.apply(env, {"block_xyz": p.tolist(), "coverage": float(env.coverage())})
            poses, actions, covers = trace(env, options[NAMES.index(name)], seed, budget)
            floor = min(covers[-10:])
            if args.boundary:
                np.testing.assert_allclose(floor, row["outcomes"][name]["floor"], atol=1.e-8, rtol=0.)
            result = {"seed": seed, "boundary": args.boundary, "teacher": name, "floor": floor, "models": hashes}
            if floor >= .90:
                result.update(poses=poses, actions=actions, coverage=covers)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
            tmp.replace(path)
            print(f"{args.boundary}/{seed} {name} {floor:.4f}", flush=True)
    finally:
        env.close()
        fork.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--simulator-package", type=Path, required=True)
    parser.add_argument("--boundary", type=int, required=True, choices=(0, 150, 210))
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Invalid shard.")
    torch.set_num_threads(1)
    sys.path.insert(0, str(args.simulator_package.resolve() / "code"))
    from disturbance_portfolio import intervention
    from run_precision import make_simulators

    collect(args, make_simulators, intervention)
