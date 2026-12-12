"""Prepare state-action sequences from our own geometry-planner archives."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

SOURCES = (
    ("task5-independent-v1/development/clean/mpc/*.json.gz", "clean"),
    ("task5-independent-v2-final/holdout/clean/mpc/*.json.gz", "clean"),
    ("task5-clean-second-contact-holdout/*.json.gz", "clean"),
    ("task5-independent-v2-final-reset-resumed/reset_holdout/reset/mpc/*.json.gz", "disturbed"),
    ("task5-long-push/holdout/*_long_push.json.gz", "disturbed"),
    ("task5-finish/combined/holdout/*_both.json.gz", "disturbed"),
    ("task5-terminal-v2/holdout/*_terminal.json.gz", "disturbed"),
    ("task5-disturbance-portfolio/holdout/*_*.json.gz", "disturbed"),
    ("task5-late-reset/precision-evaluation-input/*.json.gz", "disturbed"),
)
GOAL_YAW = -np.pi / 4
HORIZON = 8


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def yaw(matrix):
    return float(np.arctan2(matrix[1][0], matrix[0][0]))


def state(tip, block, angle):
    return np.asarray([*tip[:2], *block[:2], angle], dtype=np.float32)


def features(poses):
    tip, block, angle = poses[..., :2], poses[..., 2:4], poses[..., 4]
    c, s = np.cos(angle), np.sin(angle)

    def local(v):
        return np.stack((c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]), axis=-1)

    orient = np.stack((np.cos(angle - GOAL_YAW), np.sin(angle - GOAL_YAW)), axis=-1)
    return np.concatenate((10 * tip, 10 * block, 10 * local(tip - block), 10 * local(-block), orient), axis=-1)


def validation_seed(seed):
    return int.from_bytes(sha256(str(seed).encode()).digest()[:4], "little") % 5 == 0


def read_sequence(row, condition):
    trace = row.get("trace") or row.get("actual") or row.get("selected") or row.get("portfolio")
    if trace is None:
        return None, "no_trajectory"
    boundary = (row.get("disturbance") or row.get("reset")) if condition == "disturbed" else None
    start = boundary["after_step"] if boundary else 0
    if not isinstance(trace, list) or len(trace) != 300 or [t["step"] for t in trace] != list(range(1, 301)):
        return None, "invalid_steps"
    if condition == "disturbed" and not boundary:
        return None, "missing_event"
    initial = (state(boundary["tip_xyz"], boundary["block_after"], yaw(boundary["rotation_after"])) if boundary else
               state(row["initial_state"]["tip_xyz"], row["initial_state"]["block_xyz"],
                     yaw(row["initial_state"]["block_rotation"])))
    trace = trace[start:]
    covers = np.asarray([t["coverage"] for t in trace])
    normalized_states = np.asarray([initial, *(state(t["tip_xyz"], t["block_xyz"], t["block_yaw"]) for t in trace)])
    targets = np.asarray([t["target_xy"] for t in trace], dtype=np.float32)
    if (not np.isfinite(normalized_states).all() or not np.isfinite(targets).all() or not np.isfinite(covers).all()
            or (np.abs(targets) > .22301).any() or (covers < 0).any() or (covers > 1).any()):
        return None, "invalid_values"
    return (normalized_states, targets, covers), None


def make_windows(sequence):
    states, actions, covers = sequence
    # Downweight prolonged stationary holds while keeping examples of stopping.
    motion = np.linalg.norm(actions - states[:-1, :2], axis=1)
    nonstationary = np.flatnonzero((motion > .002) | (covers < .90))
    limit = min(len(actions), (nonstationary[-1] + 25) if len(nonstationary) else 25)
    starts = np.arange(limit)
    chunk_steps = starts[:, None] + np.arange(HORIZON)
    target = actions[np.minimum(chunk_steps, len(actions) - 1)]
    obs = states[np.stack((np.maximum(starts - 1, 0), starts), axis=-1)]
    return obs, target, chunk_steps < len(actions), motion[:limit]


def prepare(root, output):
    picked = {}
    skipped = Counter()
    for pattern, condition in SOURCES:
        for path in sorted(root.glob(pattern)):
            row = load(path)
            seed = row["seed"]
            if (767000 <= seed < 767100 or 841000 <= seed < 843000 or 866000 <= seed < 866600
                    or 867000 <= seed < 867600 or 869000 <= seed < 869600
                    or 874000 <= seed < 874600 or 877000 <= seed < 877600
                    or 878000 <= seed < 878400 or 881000 <= seed < 881600
                    or 883000 <= seed < 883600):
                raise ValueError(f"Evaluation seed leaked into data paths: {seed}")
            sequence, issue = read_sequence(row, condition)
            if issue:
                skipped[issue] += 1
                continue
            score = float(min(sequence[2][-10:]))
            if score < .90:
                skipped["failed_terminal_hold"] += 1
                continue
            # Keep one successful demonstration per seed and condition.
            key = seed, condition
            if key in picked:
                skipped["duplicate_seed_condition"] += 1
                if score <= picked[key][0]:
                    continue
            picked[key] = score, path.relative_to(root).as_posix(), sequence
    metadata = []
    datasets = {key: [] for key in ("obs", "actions", "mask", "motion", "train", "disturbed", "seed")}
    for (seed, condition), (score, name, sequence) in sorted(picked.items()):
        train = not validation_seed(seed)
        obs, actions, mask, motion = make_windows(sequence)
        disturbed = condition == "disturbed"
        metadata.append({"seed": seed, "condition": condition, "hold_floor": score, "source": name,
                         "split": "train" if train else "validation", "windows": len(obs)})
        for key, data in zip(datasets, (obs, actions, mask, motion, np.full(len(obs), train),
                                         np.full(len(obs), disturbed), np.full(len(obs), seed))):
            datasets[key].append(data)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "windows.npz", **{key: np.concatenate(values) for key, values in datasets.items()})
    counts =  Counter(f'{item["split"]}/{item["condition"]}' for item in metadata)
    summary = {"selected": dict(counts), "dropped": dict(skipped), "episodes": metadata}
    (output / "data_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"selected": dict(counts), "dropped": dict(skipped),
                      "windows": sum(item["windows"] for item in metadata)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archives, args.output)
