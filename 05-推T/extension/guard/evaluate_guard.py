"""Evaluate a sustained-coverage gate for Panda contact correction."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "contact"))
import evaluate_contact as contact

import cv2
import numpy as np
import torch

SEEDS = {"development": range(765000, 765030), "confirmation": range(763000, 763100)}
METHODS = ("geometry", "guard")
WINDOW = 10
THRESHOLD = .95


def protected(trace):
    return len(trace) >= WINDOW and all(row["coverage"] >= THRESHOLD for row in trace[-WINDOW:])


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
    weight = upstream / contact.WEIGHT_PATH
    if contact.digest(weight) != contact.WEIGHT_SHA:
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
    sources = [Path(__file__), Path(contact.__file__), Path(contact.Episode.step.__code__.co_filename),
               Path(contact.candidates.__code__.co_filename), Path(contact.ContactPush.target.__code__.co_filename),
               Path(rp.__file__), upstream / "src/panda_env.py", upstream / "src/models/act_plus.py",
               *sorted(Path(rp.__file__).parent.glob("robosuite_assets/*.xml"))]
    settings = {"steps": contact.HORIZON, "guard": {"window": WINDOW, "coverage": THRESHOLD},
                "weights_sha256": contact.WEIGHT_SHA, "code_sha256": {p.name: contact.digest(p) for p in sources},
                "versions": {name: version(name) for name in ("mujoco", "robosuite", "torch", "numpy", "opencv-python")},
                "gpu": torch.cuda.get_device_name()}
    selected = None
    if args.split == "confirmation":
        frozen = root / "selection.json"
        record = contact.read(frozen)
        if record["selected"] != "guard" or record["settings"] != settings:
            parser.error("Confirmation requires the frozen guard and runtime settings")
        selected = contact.digest(frozen)
    seeds = list(SEEDS[args.split])[args.shard::args.shards]
    identity = {"settings": settings, "split": args.split, "seeds": seeds, "shard": args.shard,
                "shards": args.shards, "methods": list(METHODS), "selection_sha256": selected}
    out = root / args.split / f"shard{args.shard}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    if manifest.exists() and contact.read(manifest) != identity:
        raise ValueError(f"Run identity differs at {manifest}")
    if not manifest.exists():
        contact.write_json(manifest, identity)
    policy = contact.load_act(weight, torch.device("cuda"))
    env = CalibratedPandaPushT(offscreen=False, success_coverage=.90, view="dual",
                              proj_mode="aligned", servo_mode="calibrated")
    try:
        for seed in seeds:
            for method in METHODS:
                path = out / f"{seed}_{method}.json.gz"
                if path.exists():
                    continue
                gate = (lambda trace: not protected(trace)) if method == "guard" else None
                row = contact.run_episode(env, rp, policy, seed, "geometry", recovery_allowed=gate)
                row["condition"] = method
                contact.write_json(path, row)
                print(json.dumps({"seed": seed, "method": method, "final95": row["hold95"]["final"],
                                  "final90": row["hold90"]["final"], "recovery": bool(row["recovery"]),
                                  "blocked": len(row.get("blocked_recoveries", []))}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()

