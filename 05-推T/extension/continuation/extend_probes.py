"""Extend verified contact probes through another 32 ACT control steps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "contact"))
from probe_contacts import BRANCH_STEPS, GAIN, MIN_INITIAL_GAIN, WEIGHT_PATH, WEIGHT_SHA, digest, load_act, read, replay_prefix, terminal, try_push, write_json

import cv2
import numpy as np
import torch

EXTRA = 32


def continue_act(episode, count):
    trace = []
    for _ in range(count):
        episode.prepare()
        trace.append(episode.step())
    return trace


def extend_scene(env, rp, policy, prior, measured):
    if prior["seed"] != measured["seed"]:
        raise ValueError("Probe scene mismatch")
    seed = prior["seed"]
    output = []
    for case in measured["cases"]:
        snapshot = next(row["snapshot"] for row in prior["cases"] if row["snapshot"]["step"] == case["step"])
        if snapshot["full_state_hash"] != case["initial_state_hash"]:
            raise ValueError("Probe start-state mismatch")
        baseline = prior["baseline"]
        episode = replay_prefix(env, rp, policy, baseline, snapshot, seed)
        original = np.asarray(snapshot["original_board_chunk"], dtype=np.float32)
        reference = [episode.step(replay_xy=rp.board_to_xy(original))]
        reference.extend(continue_act(episode, BRANCH_STEPS + EXTRA - 1))
        if reference[:BRANCH_STEPS] != case["reference_trace"]:
            raise ValueError("Archived ACT reference diverged")
        reference_end = terminal(reference)
        branches = []
        for branch in case["pushes"]:
            episode = replay_prefix(env, rp, policy, baseline, snapshot, seed)
            replay = try_push(episode, branch["plan"])
            if replay["trace"] != branch["trace"]:
                raise ValueError(f"Archived contact trace diverged at {seed=}, step {case['step']}")
            continuation = continue_act(episode, EXTRA)
            end = terminal(continuation)
            accepted = (end >= .95 and end - reference_end >= GAIN
                        and end - case["initial_coverage"] >= MIN_INITIAL_GAIN and branch["contact_samples"] > 0)
            branches.append({"short": branch["usable"], "long": accepted, "short_min10": branch["end_min10"],
                             "long_min10": end, "continuation": continuation})
        output.append({"step": case["step"], "initial_state_hash": case["initial_state_hash"],
                       "initial_coverage": case["initial_coverage"], "ref_short_min10": case["reference_end_min10"],
                       "ref_long_min10": reference_end, "reference_continuation": reference[BRANCH_STEPS:],
                       "branches": branches})
    return {"seed": seed, "cases": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=range(8), required=True)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    weight = upstream / WEIGHT_PATH
    if digest(weight) != WEIGHT_SHA:
        raise ValueError("Checkpoint fingerprint mismatch")
    sys.path.insert(0, str(upstream))
    from src.panda_env import CalibratedPandaPushT, rp

    random.seed(541)
    np.random.seed(541)
    torch.manual_seed(541)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    shard = f"shard{args.shard}"
    probe, prior = args.probe / shard, args.prior / shard
    out = args.output / shard
    source = read(probe / "run.json")
    seeds = source["seeds"]
    out.mkdir(parents=True, exist_ok=True)
    identity = {"seeds": seeds, "extra_steps": EXTRA, "weight_sha256": WEIGHT_SHA,
                "short_probe_sha256": digest(probe / "run.json"),
                "source_sha256": {p.name: digest(p) for p in (Path(__file__), Path(try_push.__code__.co_filename),
                    Path(replay_prefix.__code__.co_filename), upstream / "src/panda_env.py", Path(rp.__file__))},
                "probe_files": {str(seed): digest(probe / f"{seed}.json.gz") for seed in seeds}}
    path = out / "run.json"
    if path.exists() and read(path) != identity:
        raise ValueError("Different run identity")
    write_json(path, identity)
    policy = load_act(weight, torch.device("cuda"))
    env = CalibratedPandaPushT(offscreen=False, success_coverage=.90, view="dual",
                              proj_mode="aligned", servo_mode="calibrated")
    try:
        for seed in seeds:
            filename = f"{seed}.json.gz"
            destination = out / filename
            if destination.exists():
                continue
            if digest(prior / filename) != source["input_sha256"][str(seed)]:
                raise ValueError("Archived source has changed")
            row = extend_scene(env, rp, policy, read(prior / filename), read(probe / filename))
            write_json(destination, row)
            print(json.dumps({"seed": seed, "cases": len(row["cases"])}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()

