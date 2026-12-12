"""Evaluate ACT++ checkpoints in paired Panda Push-T scenes."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import HORIZON, WEIGHT_PATH, WEIGHT_SHA, digest, load_act, rollout, write_json
from summarize import read_json

import cv2
import numpy as np
import torch

SEEDS = {"smoke": range(759900, 759901), "development": range(759000, 759030),
         "confirmation": range(760000, 760100)}
CANDIDATES = ("uniform-300", "targeted-300", "uniform-900", "targeted-900")
CONDITION = "fixed4_settle"


def checkpoint_path(root, upstream, name):
    if name == "baseline":
        return upstream / WEIGHT_PATH
    arm, step = name.split("-")
    return root / "checkpoints" / arm / f"step_{int(step):04d}.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=SEEDS, required=True)
    parser.add_argument("--weights", nargs="+", choices=("baseline", *CANDIDATES), required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= len(SEEDS[args.split]):
        parser.error("Invalid shard")
    if len(args.weights) != len(set(args.weights)):
        parser.error("Duplicate checkpoint")
    seeds = list(SEEDS[args.split])[args.shard::args.shards]
    upstream = args.upstream.resolve()
    root = args.root.resolve()
    paths = {name: checkpoint_path(root, upstream, name) for name in args.weights}
    fingerprints = {name: digest(path) for name, path in paths.items()}
    if digest(upstream / WEIGHT_PATH) != WEIGHT_SHA:
        raise ValueError("Source checkpoint fingerprint mismatch")
    for name, fingerprint in fingerprints.items():
        if name == "baseline":
            continue
        arm, step = name.split("-")
        record = read_json(paths[name].with_suffix(".json"))
        if record["checkpoint_sha256"] != fingerprint or record["arm"] != arm or record["update"] != int(step):
            raise ValueError(f"Training record mismatch for {name}")
    selection_sha = None
    if args.split == "confirmation":
        selection_path = root / "selection.json"
        selection = read_json(selection_path)
        if not selection["selected"] or fingerprints != selection["confirmation_sha256"]:
            parser.error("Confirmation must use the two checkpoints frozen by development")
        selection_sha = digest(selection_path)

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
    sources = [Path(__file__), Path(rollout.__code__.co_filename), upstream / "src/panda_env.py",
               upstream / "src/models/act_plus.py", Path(rp.__file__),
               *sorted(Path(rp.__file__).parent.glob("robosuite_assets/*.xml"))]
    manifest = {
        "split": args.split, "shard": args.shard, "shards": args.shards, "seeds": seeds,
        "steps": HORIZON, "eval_condition": CONDITION, "view": "dual", "projection": "aligned",
        "servo": "calibrated", "weights_sha256": fingerprints, "selection_sha256": selection_sha,
        "source_sha256": {p.name: digest(p) for p in sources},
        "gpu": torch.cuda.get_device_name(),
        "versions": {name: version(name) for name in (
            "torch", "torchvision", "numpy", "mujoco", "robosuite", "scipy", "opencv-python")},
    }
    output = root / args.split / f"shard{args.shard}"
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / f"run_{'_'.join(args.weights)}.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError(f"Run identity differs at {manifest_path}")
    if not manifest_path.exists():
        write_json(manifest_path, manifest)

    device = torch.device("cuda")
    env = CalibratedPandaPushT(offscreen=False, success_coverage=.90, view="dual",
                              proj_mode="aligned", servo_mode="calibrated")
    try:
        for name, path in paths.items():
            pending = [(seed, output / f"{seed}_{name}.json.gz") for seed in seeds]
            pending = [(seed, dest) for seed, dest in pending if not dest.exists()]
            if not pending:
                continue
            policy = load_act(path, device)
            for seed, destination in pending:
                row = rollout(env, rp, policy, seed, CONDITION, HORIZON)
                row.update(weight=name, weight_sha256=fingerprints[name])
                write_json(destination, row)
                print(json.dumps({"seed": seed, "weight": name, "final95": row["hold95"]["final"],
                                  "final90": row["hold90"]["final"], "peak": row["peak_coverage"],
                                  "seconds": row["elapsed_rollout_s"]}), flush=True)
            del policy
    finally:
        env.close()


if __name__ == "__main__":
    main()

