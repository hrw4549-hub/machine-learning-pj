"""Compare the received Panda policy, the 95% guard, and one ACT continuation."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
EXTENSION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXTENSION / "guard"))
from evaluate_guard import contact, protected
from evaluate import HOLD_STEPS, HORIZON, WEIGHT_PATH, WEIGHT_SHA, digest, load_act, rollout, write_json

import cv2
import numpy as np
import torch

SEEDS = {"development": range(766000, 766030), "confirmation": range(767000, 767100)}
STALL = {"first_step": 61, "window": 20, "max_coverage": .90, "coverage_range": .02,
         "block_m": .004, "tip_m": .012, "chunk_steps": 12}
GATE = "Both terminal counts must be at least guard's and at least one must be higher."


def continuation(trace, step):
    length = STALL["chunk_steps"]
    if step < STALL["first_step"] or step + length - 1 > HORIZON:
        return 0
    if any(row["coverage"] >= STALL["max_coverage"] for row in trace):
        return 0
    window = trace[-STALL["window"]:]
    if np.ptp([row["coverage"] for row in window]) > STALL["coverage_range"]:
        return 0
    for field, limit in (("block_xyz", "block_m"), ("tip_xyz", "tip_m")):
        xy = np.array([row[field][:2] for row in window])
        if np.linalg.norm(xy - xy[-1], axis=1).max() > STALL[limit]:
            return 0
    return length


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
    sources = [
        Path(__file__), Path(rollout.__code__.co_filename), Path(protected.__code__.co_filename),
        Path(contact.__file__), Path(contact.Episode.step.__code__.co_filename),
        Path(contact.candidates.__code__.co_filename), Path(contact.ContactPush.target.__code__.co_filename),
        Path(rp.__file__), upstream / "src/panda_env.py", upstream / "src/models/act_plus.py",
        *sorted(Path(rp.__file__).parent.glob("robosuite_assets/*.xml")),
    ]
    settings = {"steps": HORIZON, "hold_steps": HOLD_STEPS, "projection": "aligned",
                "servo": "calibrated", "fixed_exec_steps": 4, "stall": STALL, "gate": GATE,
                "weights_sha256": WEIGHT_SHA, "source_sha256": {p.name: digest(p) for p in sources},
                "versions": {name: version(name) for name in ("mujoco", "robosuite", "torch", "numpy", "opencv-python")},
                "gpu": torch.cuda.get_device_name()}
    selection_sha = None
    if args.split == "development":
        methods = ["guard", "continuation"]
    else:
        path = root / "selection.json"
        selection = contact.read(path)
        if selection["settings"] != settings or selection["selected"] not in ("guard", "continuation"):
            raise ValueError("Confirmation requires a frozen choice in the same runtime")
        methods = ["received", "guard"]
        if selection["selected"] == "continuation":
            methods.append("continuation")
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
                if method == "received":
                    row = rollout(env, rp, policy, seed, "fixed4", HORIZON)
                else:
                    row = contact.run_episode(env, rp, policy, seed, "geometry",
                                              recovery_allowed=lambda trace: not protected(trace),
                                              continuation=continuation if method == "continuation" else None)
                row["condition"] = method
                write_json(path, row)
                print(json.dumps({"seed": seed, "method": method, "continuation": row.get("continuation"),
                                  "final90": row["hold90"]["final"], "final95": row["hold95"]["final"]}),
                      flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
