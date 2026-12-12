"""Check checkpoint updates and characterize the oversampled 2D correction windows."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import WEIGHT_PATH, WEIGHT_SHA, digest, write_json
from summarize import read_json

from eval_weights import CANDIDATES, checkpoint_path


def inspect_weights(root, upstream, manifest):
    path = upstream / WEIGHT_PATH
    if digest(path) != WEIGHT_SHA:
        raise ValueError("Baseline checkpoint differs from the delivery")
    parent = torch.load(path, map_location="cpu", weights_only=True)
    reference = parent["model"]
    trainable = set(manifest["trainable_names"])
    result = {}
    for name in CANDIDATES:
        path = checkpoint_path(root, upstream, name)
        record = read_json(path.with_suffix(".json"))
        fingerprint = digest(path)
        if fingerprint != record["checkpoint_sha256"] or digest(root / "training.json") != record["training_manifest_sha256"]:
            raise ValueError(f"Checkpoint manifest mismatch for {name}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        weights = payload["model"]
        if (weights.keys() != reference.keys() or payload["normalization"] != parent["normalization"] or
                payload["config"] != parent["config"] or payload["parent_sha256"] != WEIGHT_SHA or
                payload["step"] != parent["step"] + record["update"]):
            raise ValueError(f"Incompatible checkpoint {name}")
        altered = set()
        squared_delta, squared_parent, peak_delta = 0.0, 0.0, 0.0
        for key, baseline in reference.items():
            state = weights[key]
            if not torch.equal(state, baseline):
                if key not in trainable or not torch.isfinite(state).all():
                    raise ValueError(f"Unexpected change in {name} for {key}")
                altered.add(key)
                delta = state.to(torch.float64) - baseline.to(torch.float64)
                squared_delta += delta.square().sum().item()
                squared_parent += baseline.to(torch.float64).square().sum().item()
                peak_delta = max(peak_delta, delta.abs().max().item())
        if altered != trainable:
            raise ValueError(f"Some trainable parameters did not change in {name}")
        result[name] = {"sha256": fingerprint, "tensors_changed": len(altered),
                        "relative_l2_delta": (squared_delta / squared_parent) ** .5,
                        "max_parameter_delta": peak_delta}
    return result


def inspect_examples(data_root, manifest):
    accepted = data_root / "human_corrections" / "accepted"
    low, high = manifest["target_pre_coverage"]
    threshold = manifest["min_board_target_displacement"]
    counts = {"eligible": 0, "block_moved_by_at_least_one_board_unit": 0,
              "block_rotated_by_at_least_one_degree": 0, "translation_or_rotation": 0,
              "coverage_up_ge_1pp": 0, "coverage_down_ge_1pp": 0,
              "coverage_before_90_955": 0, "four_valid_actions": 0}
    for ep in manifest["human_episodes"]:
        path = accepted / f"{ep['episode']}.json"
        meta = read_json(path)
        data_path = accepted / meta["npz_file"]
        if digest(data_path) != ep["npz_sha256"]:
            raise ValueError(f"Human actions changed for {ep['episode']}")
        with np.load(data_path, allow_pickle=False) as bundle:
            coverage = bundle["coverage_after"]
            pre = np.r_[np.nan, coverage[:-1]]
            move = np.linalg.norm(bundle["actions"] - bundle["agent_pos"], axis=1)
            idx = np.flatnonzero(bundle["human"] & (pre >= low) & (pre < high) & (move >= threshold))
            if len(idx) != ep["eligible"]:
                raise ValueError(f"Unexpected near-goal count for {ep['episode']}")
            counts["eligible"] += len(idx)
            counts["coverage_before_90_955"] += int((pre[idx] >= .90).sum())
            idx = idx[idx + 3 < len(coverage)]
            counts["four_valid_actions"] += len(idx)
            delta = coverage[idx + 3] - pre[idx]
            counts["coverage_up_ge_1pp"] += int((delta >= .01).sum())
            counts["coverage_down_ge_1pp"] += int((delta <= -.01).sum())
            block = bundle["state_after"][:, 2:4]
            distance = np.linalg.norm(block[idx + 3] - block[idx - 1], axis=1)
            yaw_delta = bundle["state_after"][idx + 3, 4] - bundle["state_after"][idx - 1, 4]
            rotation = np.abs((yaw_delta + np.pi) % (2 * np.pi) - np.pi)
            translated = distance >= 1
            rotated = rotation >= np.deg2rad(1)
            counts["block_moved_by_at_least_one_board_unit"] += int(translated.sum())
            counts["block_rotated_by_at_least_one_degree"] += int(rotated.sum())
            counts["translation_or_rotation"] += int((translated | rotated).sum())
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = read_json(args.root / "training.json")
    evidence = {"checkpoints": inspect_weights(args.root, args.upstream, manifest),
                "human_sampling": inspect_examples(args.data_root, manifest)}
    write_json(args.root / "training_audit.json", evidence)


if __name__ == "__main__":
    main()

