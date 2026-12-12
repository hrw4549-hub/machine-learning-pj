"""Evaluate one planar recontact intervention with the frozen ACT++ checkpoint."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
EXTENSION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXTENSION / "stall"))
from evaluate_stall import (
    HOLD_STEPS, HORIZON, STALL, WEIGHT_PATH, WEIGHT_SHA, contact, continuation,
    digest, load_act, protected, rollout, write_json,
)
from contact_path import rotation

import cv2
import numpy as np
import torch

SEEDS = {"development": range(768000, 768060), "confirmation": range(769000, 769100)}
RULE = {"first_step": 101, "last_step": 270, "window": 30, "max_coverage": .90,
        "coverage_range": .02, "tip_m": .015, "push_m": .007, "yaw_m_per_rad": .03,
        "path_cost": .10}
GATE = "Neither terminal count falls and at least one increases relative to the current controller."


def inactive(trace, step):
    if not RULE["first_step"] <= step <= RULE["last_step"]:
        return False
    if any(row["coverage"] >= RULE["max_coverage"] for row in trace):
        return False
    window = RULE["window"]
    if trace[-1]["contact_samples"] != trace[-window - 1]["contact_samples"]:
        return False
    tail = trace[-window:]
    xy = np.array([r["tip_xyz"][:2] for r in tail])
    return (np.ptp([r["coverage"] for r in tail]) <= RULE["coverage_range"]
            and np.linalg.norm(xy - xy[-1], axis=1).max() <= RULE["tip_m"])


def recontact(episode, trace, step):
    if not inactive(trace, step):
        return None
    rp, env = episode.rp, episode.env
    block, basis = env.block_pose()
    yaw = float(np.arctan2(basis[1, 0], basis[0, 0]))
    center_offset = np.array([0., -40.7142857]) * rp.SCALE
    goal_com = rp.CENTER + rotation(rp.GOAL_YAW) @ center_offset

    def rank(xy, angle, distance):
        com = xy + rotation(angle) @ center_offset
        yaw_error = abs((angle - rp.GOAL_YAW + np.pi) % (2 * np.pi) - np.pi)
        return -float(np.linalg.norm(com - goal_com) + RULE["yaw_m_per_rad"] * yaw_error
                      + RULE["path_cost"] * distance)

    plans = contact.candidates(rp, block[:2], yaw, env.tip_pos()[:2], episode.coverage,
                               penetrations=(RULE["push_m"],), rank=rank)
    return next(iter(plans), None)


def run(env, rp, policy, seed, method):
    if method == "received":
        result = rollout(env, rp, policy, seed, "fixed4", HORIZON)
    else:
        result = contact.run_episode(
            env, rp, policy, seed, "geometry", recovery_allowed=lambda trace: not protected(trace),
            continuation=continuation, recontact=recontact if method == "recontact" else None,
        )
    result["condition"] = method
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=SEEDS, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= len(SEEDS[args.split]):
        parser.error("Invalid shard")
    root, upstream = args.root.resolve(), args.upstream.resolve()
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
    source = list(dict.fromkeys([
        Path(__file__), Path(continuation.__code__.co_filename), Path(protected.__code__.co_filename),
        Path(rollout.__code__.co_filename), Path(contact.__file__),
        Path(contact.Episode.step.__code__.co_filename), Path(contact.candidates.__code__.co_filename),
        Path(contact.ContactPush.target.__code__.co_filename), Path(rp.__file__),
        upstream / "src/panda_env.py", upstream / "src/models/act_plus.py",
        *sorted(Path(rp.__file__).parent.glob("robosuite_assets/*.xml")),
    ]))
    settings = {
        "steps": HORIZON, "hold_steps": HOLD_STEPS, "projection": "aligned", "servo": "calibrated",
        "fixed_exec_steps": 4, "stall": STALL, "recontact": RULE, "gate": GATE,
        "weights_sha256": WEIGHT_SHA, "sources_sha256": {p.name: digest(p) for p in source},
        "versions": {n: version(n) for n in ("mujoco", "robosuite", "torch", "numpy", "opencv-python")},
        "gpu": torch.cuda.get_device_name(),
    }
    methods = ["current", "recontact"]
    selection_sha = None
    if args.split == "confirmation":
        path = root / "selection.json"
        selection = contact.read(path)
        if selection["settings"] != settings or selection["selected"] != "recontact":
            parser.error("Confirmation requires the candidate to pass development in the same runtime")
        methods.insert(0, "received")
        selection_sha = digest(path)
    seeds = list(SEEDS[args.split])[args.shard::args.shards]
    out = root / args.split / f"shard{args.shard}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    identity = {"settings": settings, "split": args.split, "seeds": seeds, "shard": args.shard,
                "shards": args.shards, "methods": methods, "selection_sha256": selection_sha}
    if manifest.exists() and contact.read(manifest) != identity:
        raise ValueError(f"Run identity differs at {manifest}")
    if not manifest.exists():
        write_json(manifest, identity)
    policy = load_act(weight, torch.device("cuda"))
    env = CalibratedPandaPushT(offscreen=False, success_coverage=.90, view="dual",
                              proj_mode="aligned", servo_mode="calibrated")
    try:
        for seed in seeds:
            for method in methods:
                path = out / f"{seed}_{method}.json.gz"
                if path.exists():
                    continue
                row = run(env, rp, policy, seed, method)
                write_json(path, row)
                event = row.get("recontact")
                print(json.dumps({"seed": seed, "method": method, "final90": row["hold90"]["final"],
                                  "final95": row["hold95"]["final"],
                                  "recontact": {k: v for k, v in event.items() if k != "plan"} if event else None}),
                      flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
