"""Label momentary ensemble reweighting using the entire remaining recovery."""

import argparse
from collections import deque
import json
from pathlib import Path
import sys

import numpy as np
import torch

from evaluate import Policy, STEPS, state, yaw
from evaluate_clean_stability import digest
from evaluate_ensemble_stability import CHECKPOINTS
from recovery_blend import DECISION_STEP, DURATION, WEIGHTS, eligible, features, make_base, predicted_overlap

START = {150: 897000, 210: 898000}
COUNT = 96


def observe(env):
    block, rotation = env.block_pose()
    return state(env.tip_pos(), block, yaw(rotation))


def roll(env, policy, steps, weight=.5, duration=0):
    coverage = []
    for i in range(steps):
        pose = observe(env)
        current = weight if i < duration and predicted_overlap(policy, pose) < .90 else .5
        env.execute_xy(policy.action(env, pose, gru_weight=current))
        coverage.append(float(env.coverage()))
    return coverage


def copy_policy(live, probe):
    probe.history = deque(live.history, maxlen=live.history.maxlen)
    probe.pending = deque(live.pending)
    probe.previous = live.previous
    probe.stopped_target = live.stopped_target


@torch.inference_mode()
def label(env, fork, copier, live, probe, budget, seed):
    live.reset(seed)
    first = observe(env)
    initial_overlap = predicted_overlap(live, first)
    roll(env, live, DECISION_STEP)
    pose = observe(env)
    overlap = predicted_overlap(live, pose)
    if not eligible(live, overlap):
        return None
    vector = features(live, pose, first, initial_overlap, overlap, budget)
    trajectories = []
    for w in WEIGHTS:
        copier.sync_fork(env)
        copy_policy(live, probe)
        trajectories.append(roll(fork, probe, budget - DECISION_STEP, w, DURATION))
    baseline = roll(env, live, budget - DECISION_STEP)
    np.testing.assert_array_equal(trajectories[0], baseline)
    return {"features": vector.tolist(), "coverage": trajectories}


def run(args):
    sys.path.insert(0, str(args.simulator_package / "code"))
    from disturbance_portfolio import intervention
    from protocol import write_json
    from run_precision import make_simulators
    from simulation_state import LocalPreview

    boundary = args.boundary
    out = args.runs / "blend/data"
    out.mkdir(parents=True, exist_ok=True)
    opener_path = args.runs / "directional/step_007000.pt"
    provenance = {name: digest(args.runs / name) for name in CHECKPOINTS}
    if provenance != CHECKPOINTS:
        raise ValueError("The recovery source must be the frozen historical ensemble.")
    opener = Policy(opener_path, 2)
    opener_hash = digest(opener_path)
    live, probe = make_base(args.runs), make_base(args.runs)
    env, fork, rp = make_simulators()
    copier = LocalPreview(fork)
    try:
        for index in range(args.shard, COUNT, args.shards):
            seed = START[boundary] + index
            path = out / f"{seed}.json"
            if path.exists():
                continue
            env.reset_scene(rp.scene_for(seed))
            pos, rot = (p.copy() for p in env.block_pose())
            opener.reset(seed)
            roll(env, opener, boundary)
            event = intervention(env, rp, pos, rot, range(boundary))
            row = {"seed": seed, "boundary": boundary, "models": provenance, "opener": opener_hash,
                   "legal": event is not None, "sample": None}
            if event is not None:
                event.apply(env, {"block_xyz": env.block_pose()[0].tolist(), "coverage": float(env.coverage())})
                row["sample"] = label(env, fork, copier, live, probe, STEPS - boundary, seed)
            write_json(path, row)
            print(boundary, seed, row["legal"], row["sample"] is not None, flush=True)
    finally:
        env.close()
        fork.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--simulator-package", type=Path, default=Path(__file__).resolve().parent / "simulator")
    parser.add_argument("--boundary", type=int, choices=tuple(START), required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= COUNT:
        parser.error("Invalid shard.")
    torch.set_num_threads(1)
    run(args)

