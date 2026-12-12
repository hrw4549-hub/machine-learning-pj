"""Audit source demonstrations without modifying or silently discarding them."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import zarr

from train_rankers import digest, write_json
from summarize import read_json


def bad_rows(values, low=None, high=None):
    flat = values.reshape(len(values), -1)
    bad = ~np.isfinite(flat)
    if low is not None:
        bad |= flat < low
    if high is not None:
        bad |= flat > high
    return np.flatnonzero(bad.any(axis=1)).tolist()


def constant_frames(images):
    flat = images.reshape(len(images), -1)
    return np.flatnonzero(flat.max(axis=1) == flat.min(axis=1)).tolist()


def audit_public(root):
    path = root / "source.json"
    manifest = read_json(path)
    relative = manifest["zarr_path"].replace("\\", "/").removeprefix("data/")
    folder = root / relative
    z = zarr.open(str(folder), mode="r")
    ends = z["meta/episode_ends"][:]
    total = manifest["transitions"]
    specs = {"img": (total, 96, 96, 3), "state": (total, 5), "action": (total, 2),
             "keypoint": (total, 9, 2), "n_contacts": (total, 1)}
    for name, shape in specs.items():
        array = z[f"data/{name}"]
        if array.shape != shape or array.dtype != np.float32:
            raise ValueError(f"Wrong shape or dtype for {name}")
    if (ends.dtype.kind != "i" or ends.shape != (manifest["episodes"],)
            or not np.all(np.diff(np.r_[0, ends]) > 1) or ends[-1] != total):
        raise ValueError("Invalid episode boundaries")
    splits = {name: manifest["splits"][name] for name in ("train_all", "valid", "test")}
    ids = [x for split in splits.values() for x in split]
    if [len(v) for v in splits.values()] != [166, 20, 20] or sorted(ids) != list(range(len(ends))):
        raise ValueError("Public episode IDs overlap or are missing")
    fold = {i: name for name, split in splits.items() for i in split}
    failures = defaultdict(list)
    hashes = defaultdict(list)
    train_command_offset = []
    for i, (start, end) in enumerate(zip(np.r_[0, ends[:-1]], ends)):
        sl = slice(start, end)
        columns = {name: z[f"data/{name}"][sl] for name in specs}
        observations = columns["img"]
        state = columns["state"]
        action = columns["action"]
        numbers = {
            "image_nonfinite_or_out_of_range": bad_rows(observations, 0, 255),
            "constant_image": constant_frames(observations),
            "state_nonfinite": bad_rows(state),
            "state_xy_out_of_range": bad_rows(state[:, :4], 0, 512),
            "action_nonfinite_or_out_of_range": bad_rows(action, 0, 512),
            "keypoint_nonfinite": bad_rows(columns["keypoint"]),
            "contact_invalid": bad_rows(columns["n_contacts"], 0, 2),
        }
        for issue, frames in numbers.items():
            failures[issue].extend({"episode": i, "row": t, "split": fold[i]} for t in frames)
        # Hash the frame/state/action series that would actually reach the trainer.
        value = sha256()
        for name in ("img", "state", "action"):
            value.update(columns[name][:-1].tobytes())
        hashes[value.hexdigest()].append(i)
        if fold[i] == "train_all":
            train_command_offset.extend(np.linalg.norm(action[:-1] - state[:-1, :2], axis=1).tolist())
    duplicates = [rows for rows in hashes.values() if len(rows) > 1]
    crossing = [rows for rows in duplicates if len({fold[i] for i in rows}) > 1]
    return {"episodes": len(ends), "frames": int(ends[-1]),
            "splits": {key: len(value) for key, value in splits.items()},
            "source_manifest_sha256": digest(path), "zarr_shards": sum(p.is_file() for p in folder.rglob("*")),
            "bad_counts": {key: len(value) for key, value in failures.items()}, "bad_rows": dict(failures),
            "duplicate_episodes": duplicates, "duplicate_episodes_cross_split": crossing,
            "training_command_offset_99pct_board": float(np.percentile(train_command_offset, 99)),
            "training_command_offset_max_board": max(train_command_offset)}


def audit_human(root, snapshot_path):
    directory = root / "human_corrections" / "accepted"
    snapshot = read_json(snapshot_path)
    expected = {row["id"]: row for row in snapshot["episodes"]}
    metas = {p.stem: p for p in directory.glob("*.json")}
    if expected.keys() != metas.keys():
        raise ValueError("Accepted human input differs from the snapshot")
    records = []
    hashes = set()
    totals = Counter()
    for key, path in sorted(metas.items()):
        meta = read_json(path)
        data = (path.parent / meta["npz_file"]).resolve()
        if (data.parent != path.parent.resolve() or data.suffix != ".npz"
                or digest(path) != expected[key]["metadata_sha256"] or digest(data) != meta["npz_sha256"]
                or meta["accepted"] is not True or meta["schema"] != "pusht_human_correction_v1"):
            raise ValueError(f"Unverified demonstration {key}")
        if meta["npz_sha256"] in hashes:
            raise ValueError(f"Duplicate human demonstration {key}")
        hashes.add(meta["npz_sha256"])
        with np.load(data, allow_pickle=False) as a:
            images, pos, act, h, after, state = (a[n] for n in (
                "images", "agent_pos", "actions", "human", "coverage_after", "state_after"))
            n = len(pos)
            if (images.shape != (n, 96, 96, 3) or images.dtype != np.uint8
                    or pos.shape != (n, 2) or act.shape != (n, 2) or h.shape != (n,)
                    or h.dtype != np.bool_ or after.shape != (n,) or state.shape != (n, 5)):
                raise ValueError(f"Invalid human array shapes or dtypes at {key}")
            human = np.flatnonzero(h)
            if (len(human) < 10 or len(human) != expected[key]["human_steps"]
                    or not h[human[0]:].all() or not (after[-10:] >= .95).all()):
                raise ValueError(f"Invalid accepted takeover suffix at {key}")
            checked = {"frames": n, "human_frames": len(human), "policy_prefix": int(human[0]),
                       "image_constant": len(constant_frames(images)), "bad_position": len(bad_rows(pos, 0, 512)),
                       "bad_action": len(bad_rows(act, 0, 512)), "bad_coverage": len(bad_rows(after, 0, 1)),
                       "bad_post_state": len(bad_rows(state)),
                       "position_time_mismatch": int((np.abs(pos[1:] - state[:-1, :2]).max(1) > 1e-4).sum()),
                       "short_command_human": int((np.linalg.norm(pos[h] - act[h], axis=1) < 1).sum())}
            totals.update(checked)
            records.append({"id": key, "seed": meta["scene_seed"], "metadata_sha256": digest(path),
                            "npz_sha256": meta["npz_sha256"], **checked})
    if len({row["seed"] for row in records}) != len(records):
        raise ValueError("Duplicate human scene seed")
    return {"episodes": len(records), "totals": dict(totals), "records": records,
            "snapshot_sha256": digest(snapshot_path)}


def audit_panda(corrections):
    manifest = read_json(corrections / "dataset.json")
    if manifest["schema"] != "panda_pusht_contact_correction_v1":
        raise ValueError("Unexpected Panda demonstration schema")
    totals = Counter()
    scenes, keys = set(), set()
    for row in manifest["episodes"]:
        p = (corrections / row["path"]).resolve()
        key = (row["seed"], row["step"])
        if p.parent != corrections.resolve() or key in keys or digest(p) != row["sha256"]:
            raise ValueError(f"Unverified Panda demonstration {key}")
        keys.add(key)
        scenes.add(row["seed"])
        with np.load(p, allow_pickle=False) as a:
            n = row["steps"]
            phase = a["phase"]
            if (a["images"].shape != (n, 2, 96, 96, 3) or a["images"].dtype != np.uint8
                    or a["agent_pos"].shape != (n, 2, 2) or a["actions"].shape != (n, 2)
                    or a["agent_pos"].dtype != np.float32 or a["actions"].dtype != np.float32
                    or phase.shape != (n,) or set(phase) - {"approach", "push", "settle"}
                    or a["coverage_after"].shape != (n,) or a["pre_coverage"].shape != (n,)):
                raise ValueError(f"Invalid Panda array schema at {key}")
            totals.update({"frames": n, "bad_actions": len(bad_rows(a["actions"], 0, 512)),
                           "bad_positions": len(bad_rows(a["agent_pos"], 0, 512)),
                           "bad_coverage": len(bad_rows(a["coverage_after"], 0, 1)) + len(bad_rows(a["pre_coverage"], 0, 1)),
                           "bad_pose": len(bad_rows(a["block_pose_after"])),
                           "image_alignment_mismatch": int((a["images"][1:, 0] != a["images"][:-1, 1]).any(axis=(1, 2, 3)).sum()),
                           "pos_alignment_mismatch": int((a["agent_pos"][1:, 0] != a["agent_pos"][:-1, 1]).any(axis=1).sum()),
                           "coverage_alignment_mismatch": int((a["pre_coverage"][1:] != a["coverage_after"][:-1]).sum()),
                           "terminal_missing": int(np.min(a["coverage_after"][-10:]) < .95),
                           "push_contact_missing": int(not ((phase == "push") & (a["contact_samples"] > 0)).any())})
            totals.update(phase.tolist())
    return {"episodes": len(keys), "source_scenes": len(scenes), "totals": dict(totals),
            "dataset_sha256": digest(corrections / "dataset.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--human-snapshot", type=Path, required=True)
    parser.add_argument("--corrections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"public": audit_public(args.data_root),
              "human": audit_human(args.data_root, args.human_snapshot),
              "panda": audit_panda(args.corrections)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print("Public flags:", result["public"]["bad_counts"], "cross-split duplicates:",
          result["public"]["duplicate_episodes_cross_split"])
    print("Human:", result["human"]["totals"], "Panda:", result["panda"]["totals"])


if __name__ == "__main__":
    main()

