"""Evaluate short- and long-window rankers in paired Panda Push-T scenes."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch

from train_windows import ARMS, FEATURES, predict, digest, write_json
from train_rankers import architecture, features
import evaluate_contact as controller
from probe_contacts import WEIGHT_PATH, WEIGHT_SHA, load_act, read

SEEDS = {"development": range(764000, 764030), "confirmation": range(763000, 763100)}
METHODS = ("geometry", *ARMS)


def load_ranker(root, arm, hashes):
    path = root / f"{arm}.pt"
    if digest(path) != hashes[arm]:
        raise ValueError(f"Unexpected weights: {arm}")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if (weights["arm"] != arm or weights["features"] != list(FEATURES)
            or weights["training_sha256"] != digest(root / "training.json")):
        raise ValueError(f"Invalid training identity: {arm}")
    model = architecture()
    model.load_state_dict(weights["model"], strict=True)
    return model.eval(), weights["center"], weights["scale"]


def make_planner(plan_geometry, ranker):
    def order(rp, xy, yaw, tip, coverage):
        plans = plan_geometry(rp, xy, yaw, tip, coverage)
        if ranker is None:
            return plans
        valid = [plan for plan in plans if plan["push_m"] == .003]
        if not valid:
            return []
        scores = predict(*ranker, [features(rp, plan, coverage) for plan in valid])
        return [valid[i] for i in sorted(range(len(valid)), key=lambda i: (-scores[i], i))]
    return order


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
    seeds = list(SEEDS[args.split])[args.shard::args.shards]
    root, upstream = args.root.resolve(), args.upstream.resolve()
    parent = upstream / WEIGHT_PATH
    if digest(parent) != WEIGHT_SHA:
        raise ValueError("Parent checkpoint fingerprint mismatch")
    hashes = read(root / "weights.json")
    plan_geometry = controller.candidates
    planners = {"geometry": make_planner(plan_geometry, None)}
    for arm in ARMS:
        planners[arm] = make_planner(plan_geometry, load_ranker(root, arm, hashes))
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
    code = [Path(__file__), Path(sys.modules["train_windows"].__file__), Path(predict.__code__.co_filename), Path(features.__code__.co_filename),
            Path(plan_geometry.__code__.co_filename), Path(controller.__file__),
            Path(controller.ContactPush.target.__code__.co_filename), Path(controller.Episode.step.__code__.co_filename),
            Path(rp.__file__), upstream / "src/panda_env.py", upstream / "src/models/act_plus.py",
            *sorted(Path(rp.__file__).parent.glob("robosuite_assets/*.xml"))]
    identity = {"split": args.split, "seeds": seeds, "shard": args.shard, "shards": args.shards,
                "methods": list(METHODS), "weights_sha256": {**hashes, "act50k": WEIGHT_SHA},
                "training_sha256": digest(root / "training.json"), "steps": controller.HORIZON,
                "code_sha256": {p.name: digest(p) for p in code},
                "versions": {name: version(name) for name in ("mujoco", "robosuite", "torch", "numpy", "opencv-python")},
                "gpu": torch.cuda.get_device_name()}
    if args.split == "confirmation":
        selection = read(root / "selection.json")
        if (selection["selected"] != "long" or selection["weights_sha256"] != identity["weights_sha256"]
                or selection["code_sha256"] != identity["code_sha256"]):
            raise ValueError("Confirmation requires the frozen long-window model and controls")
        identity["selection_sha256"] = digest(root / "selection.json")
    out = root / args.split / f"shard{args.shard}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    if manifest.exists() and read(manifest) != identity:
        raise ValueError(f"Changed run identity at {manifest}")
    if not manifest.exists():
        write_json(manifest, identity)
    policy = load_act(parent, torch.device("cuda"))
    env = CalibratedPandaPushT(offscreen=False, success_coverage=.90, view="dual",
                              proj_mode="aligned", servo_mode="calibrated")
    try:
        for seed in seeds:
            for method in METHODS:
                out_path = out / f"{seed}_{method}.json.gz"
                if out_path.exists():
                    continue
                row = controller.run_episode(env, rp, policy, seed, "geometry", planner=planners[method])
                row["condition"] = method
                write_json(out_path, row)
                print(json.dumps({"seed": seed, "method": method, "final95": row["hold95"]["final"],
                                  "final90": row["hold90"]["final"], "trigger": bool(row["recovery"])}),
                      flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()

