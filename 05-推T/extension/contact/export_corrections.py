"""Export aligned observations and actions for the accepted Panda recovery paths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from probe_contacts import WEIGHT_PATH, WEIGHT_SHA, digest, load_act, read, replay_prefix, write_json

import cv2
import torch


def export_one(env, rp, policy, prior, case, branch, destination):
    snapshot = next(c["snapshot"] for c in prior["cases"] if c["snapshot"]["step"] == case["step"])
    if snapshot["full_state_hash"] != case["initial_state_hash"] or not branch["usable"]:
        raise ValueError("Unverified correction candidate")
    episode = replay_prefix(env, rp, policy, prior["baseline"], snapshot, prior["seed"])
    data = {"images": [], "agent_pos": [], "actions": [], "pre_coverage": [],
            "coverage_after": [], "phase": [], "contact_samples": [], "block_pose_after": []}
    for row in branch["trace"]:
        imgs, positions = episode.observations()
        before = episode.coverage
        tip = env.tip_pos()[:2]
        if before != row["pre_coverage"] or tip.tolist() != row["pre_tip_xy"]:
            raise ValueError("Branch pre-action state changed")
        contacts = env.contact_substep_samples
        applied = env.execute_xy(row["target_xy"])
        tip_after = episode.observe()
        block, rot = env.block_pose()
        yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
        if (episode.coverage != row["coverage"] or tip_after.tolist() != row["tip_xyz"]
                or block.tolist() != row["block_xyz"] or yaw != row["yaw"]
                or env.contact_substep_samples - contacts != row["contact_samples"]):
            raise ValueError("Branch action failed exact replay verification")
        data["images"].append(imgs)
        data["agent_pos"].append(positions)
        data["actions"].append(rp.xy_to_board(applied).astype(np.float32))
        data["pre_coverage"].append(before)
        data["coverage_after"].append(episode.coverage)
        data["phase"].append(row["phase"])
        data["contact_samples"].append(row["contact_samples"])
        data["block_pose_after"].append([*block[:2], yaw])
    temp = destination.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **data)
    temp.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    weight = upstream / WEIGHT_PATH
    if digest(weight) != WEIGHT_SHA:
        raise ValueError("Checkpoint fingerprint mismatch")
    sys.path.insert(0, str(upstream))
    from src.panda_env import CalibratedPandaPushT, rp

    selections = read(args.summary)["examples"]
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    policy = load_act(weight, torch.device("cuda"))
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = {int(p.name.split(".")[0]): p for p in args.prior.glob("shard*/*.json.gz")}
    results = {int(p.name.split(".")[0]): p for p in args.source.glob("shard*/*.json.gz")}
    records = []
    env = CalibratedPandaPushT(offscreen=False, success_coverage=.90, view="dual",
                              proj_mode="aligned", servo_mode="calibrated")
    try:
        for selected in selections:
            seed, step, idx = (selected[key] for key in ("seed", "step", "branch_index"))
            initial = read(inputs[seed])
            row = read(results[seed])
            case = next(c for c in row["cases"] if c["step"] == step)
            branch = case["pushes"][idx]
            path = args.output / f"{seed}_{step}.npz"
            export_one(env, rp, policy, initial, case, branch, path)
            records.append({**selected, "path": path.name, "sha256": digest(path),
                            "source_sha256": digest(results[seed]),
                            "steps": len(branch["trace"]),
                            "phase_counts": {name: sum(t["phase"] == name for t in branch["trace"])
                                             for name in ("approach", "push", "settle")}})
            print(json.dumps({"seed": seed, "step": step, "sha256": records[-1]["sha256"]}), flush=True)
    finally:
        env.close()
    write_json(args.output / "dataset.json",
               {"schema": "panda_pusht_contact_correction_v1", "probe_summary_sha256": digest(args.summary),
                "source_weights_sha256": WEIGHT_SHA, "episodes": records,
                "images": "[step,2,96,96,3] uint8 in original projection channel order, before the action",
                "agent_pos": "[step,2,2] float32, before the action, 512 board coordinates",
                "actions": "[step,2] float32 applied absolute board targets",
                "note": "Cuts from 12 training-only probe scenes. Group splits by seed; phase tags preserve settle windows."})


if __name__ == "__main__":
    main()

