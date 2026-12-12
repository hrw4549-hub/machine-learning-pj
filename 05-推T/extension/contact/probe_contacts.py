"""Execute contact-point probes from verified Panda Push-T snapshots."""
from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import json
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "direction"))
from experiment import FOLLOW, WEIGHT_PATH, WEIGHT_SHA, digest, load_act, read, replay_prefix, write_json

import cv2
import numpy as np
import torch

from contact_path import BRANCH_STEPS, MAX_APPROACH, WINDOW, candidates

GAIN = .01
MIN_INITIAL_GAIN = .005
SUCCESS = .95
SETTLE = .955


def terminal(trace):
    return min(step["coverage"] for step in trace[-WINDOW:])


def is_plateau(trace, t):
    previous = trace[max(0, t - 13):t - 1]
    positions = np.array([row["block_xyz"][:2] for row in previous])
    motion = np.linalg.norm(positions - positions[-1], axis=1).max()
    return bool(len(previous) == 12 and motion <= .004
                and np.ptp([row["coverage"] for row in previous]) <= .025)


def reference(episode, case):
    snapshot = case["snapshot"]
    original = np.asarray(snapshot["original_board_chunk"], dtype=np.float32)
    trace = [episode.step(replay_xy=episode.rp.board_to_xy(original))]
    for _ in range(1, BRANCH_STEPS):
        episode.prepare()
        trace.append(episode.step())
    if trace[:FOLLOW] != case["branches"][0]["trace"]:
        raise ValueError(f"ACT continuation differs at archived step {snapshot['step']}")
    return trace


class ContactPush:
    """Track ordered waypoints, apply the edge-normal push, and settle."""
    def __init__(self, plan):
        self.waypoints = np.asarray(plan["waypoints"])
        self.end = np.asarray(plan["end_xy"])
        self.index = 0
        self.push_steps = 0
        self.hold = None
        self.approach_steps = 0
        self.start = None
        self.failure = None

    def target(self, tip, coverage):
        if self.start is None:
            self.start = coverage
        if self.hold is not None:
            return self.hold, "settle"
        if coverage >= SETTLE or self.push_steps >= 3:
            self.hold = tip.copy()
            return self.hold, "settle"
        while self.index < len(self.waypoints) and np.linalg.norm(tip - self.waypoints[self.index]) <= .005:
            self.index += 1
        if self.index < len(self.waypoints):
            if self.approach_steps >= MAX_APPROACH or coverage < self.start - .035:
                self.failure = "approach_timeout" if self.approach_steps >= MAX_APPROACH else "approach_disturbance"
                self.hold = tip.copy()
                return self.hold, "settle"
            self.approach_steps += 1
            return self.waypoints[self.index], "approach"
        self.push_steps += 1
        return self.end, "push"


def try_push(episode, plan):
    controller = ContactPush(plan)
    trace = []
    for index in range(1, BRANCH_STEPS + 1):
        tip = episode.env.tip_pos()
        before_contact = episode.env.contact_substep_samples
        goal, phase = controller.target(tip[:2], episode.coverage)
        before = episode.coverage
        applied = episode.env.execute_xy(goal)
        new_tip = episode.observe()
        new_position, new_rot = episode.env.block_pose()
        if not (0 <= episode.coverage <= 1 and np.isfinite(new_tip).all() and np.isfinite(new_position).all()):
            raise ValueError("Invalid simulator state")
        trace.append({
            "step": index, "phase": phase, "pre_coverage": before, "coverage": episode.coverage,
            "pre_tip_xy": tip[:2].tolist(), "target_xy": applied.tolist(), "tip_xyz": new_tip.tolist(),
            "block_xyz": new_position.tolist(), "yaw": float(np.arctan2(new_rot[1, 0], new_rot[0, 0])),
            "contact_samples": episode.env.contact_substep_samples - before_contact,
        })
    return {"plan": plan, "trace": trace, "end_min10": terminal(trace),
            "contact_samples": sum(step["contact_samples"] for step in trace if step["phase"] == "push"),
            "failure": controller.failure, "peak": max(step["coverage"] for step in trace)}


def probe(env, rp, policy, row):
    seed = row["seed"]
    results = []
    for case in row["cases"]:
        if case["branches"][0]["end_min10"] >= SUCCESS:
            continue
        snapshot = case["snapshot"]
        baseline = row["baseline"]
        episode = replay_prefix(env, rp, policy, baseline, snapshot, seed)
        xyz, rot = env.block_pose()
        yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        plans = candidates(rp, xyz[:2], yaw, env.tip_pos()[:2], episode.coverage)
        continuation = reference(episode, case)
        end = terminal(continuation)
        pushes = []
        for plan in plans:
            episode = replay_prefix(env, rp, policy, baseline, snapshot, seed)
            measured = try_push(episode, plan)
            measured["usable"] = bool(measured["end_min10"] >= SUCCESS
                                      and measured["end_min10"] - end >= GAIN
                                      and measured["end_min10"] - snapshot["initial_coverage"] >= MIN_INITIAL_GAIN
                                      and measured["contact_samples"] > 0)
            pushes.append(measured)
        record = {"step": snapshot["step"], "initial_coverage": snapshot["initial_coverage"],
                  "initial_state_hash": snapshot["full_state_hash"],
                  "plateau": is_plateau(baseline["trace"], snapshot["step"]),
                  "reference_end_min10": end, "reference_trace": continuation, "pushes": pushes}
        results.append(record)
    return {"seed": seed, "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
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
    source = args.probe / f"shard{args.shard}"
    inventory = read(source / "run.json")
    if inventory["split"] != "probe" or inventory["weight_sha256"] != WEIGHT_SHA:
        raise ValueError("Unexpected source probe inventory")
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / f"shard{args.shard}"
    out.mkdir(parents=True, exist_ok=True)
    inputs = {seed: source / f"{seed}.json.gz" for seed in inventory["seeds"]}
    files = [Path(__file__), Path(candidates.__code__.co_filename), Path(replay_prefix.__code__.co_filename),
             Path(rp.__file__), upstream / "src/panda_env.py", upstream / "src/models/act_plus.py",
             *sorted(Path(rp.__file__).parent.glob("robosuite_assets/*.xml"))]
    manifest = {
        "seed_shard": args.shard, "seeds": inventory["seeds"], "source_probe_sha256": digest(source / "run.json"),
        "input_sha256": {str(seed): digest(path) for seed, path in inputs.items()},
        "weights_sha256": WEIGHT_SHA, "source_sha256": {p.name: digest(p) for p in files},
        "steps": BRANCH_STEPS, "min_gain": GAIN, "min_initial_gain": MIN_INITIAL_GAIN, "threshold": SUCCESS,
        "runtime": {name: version(name) for name in ("mujoco", "robosuite", "torch", "numpy")},
        "gpu": torch.cuda.get_device_name(),
    }
    manifest_path = out / "run.json"
    if manifest_path.exists() and read(manifest_path) != manifest:
        raise ValueError("Manifest differs; choose a new output")
    if not manifest_path.exists():
        write_json(manifest_path, manifest)
    policy = load_act(weight, torch.device("cuda"))
    env = CalibratedPandaPushT(offscreen=False, success_coverage=.90, view="dual",
                              proj_mode="aligned", servo_mode="calibrated")
    try:
        for seed, path in inputs.items():
            destination = out / f"{seed}.json.gz"
            if destination.exists():
                continue
            row = probe(env, rp, policy, read(path))
            if row["seed"] != seed:
                raise ValueError("Unexpected source scene seed")
            write_json(destination, row)
            print(json.dumps({"seed": seed, "cases": len(row["cases"]),
                              "branches": sum(len(c["pushes"]) for c in row["cases"]),
                              "usable_cases": sum(any(b["usable"] for b in c["pushes"]) for c in row["cases"])}),
                  flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()

