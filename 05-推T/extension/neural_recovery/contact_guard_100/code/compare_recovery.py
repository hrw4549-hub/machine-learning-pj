"""Select recovery variants on development scenes and independently verify the paired test."""

import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evaluate import GROUPS, fixed_scenes
from summarize import aggregate

DEV_VARIANTS = ("reactive1", "mixed", "fast", "fast1")
METRICS = ("process90", "process95", "final90", "final95")


def summarize(runs, results, split, groups=GROUPS):
    return aggregate(SimpleNamespace(archives=runs.parent, results=results, split=split, limit=None, groups=groups))


def compare_settings(reference, other):
    for key in ("checkpoint_sha256", "second_sha256", "stop_sha256", "execute", "candidates", "refine"):
        if reference[key] != other[key]:
            raise ValueError(f"Baseline configuration mismatch: {key}")


def select(runs):
    recovery = runs / "recovery"
    groups = GROUPS[1:]
    baseline = summarize(runs, runs / "dev_ensemble_hold", "validation", groups)
    trials = {name: summarize(runs, recovery / f"dev_{name}", "validation", groups) for name in DEV_VARIANTS}
    scores = {}
    for name, trial in trials.items():
        compare_settings(baseline, trial)
        differences = {group: {metric: trial["groups"][group][metric] - baseline["groups"][group][metric]
                               for metric in ("final90", "final95")} for group in groups}
        gain95 = sum(group["final95"] for group in differences.values())
        gain90 = sum(group["final90"] for group in differences.values())
        guard = all(delta >= -1 for group in differences.values() for delta in group.values())
        scores[name] = (guard and gain95 > 0, gain95, gain90,
                        sum(g["mean_final"] * g["n"] for g in trial["groups"].values()))
    best = max(scores, key=scores.__getitem__)
    return {"winner": best, "passes_development_guard": scores[best][0], "scores": scores,
            "baseline": baseline, "trials": trials}


def trace_rows(directory, group):
    rows = {}
    paths = sorted(directory.glob(f"{group}-*.json.gz")) or [directory / f"{group}.json.gz"]
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            shard = json.load(stream)
        for row in shard["episodes"]:
            seed = row["seed"]
            if seed in rows:
                raise ValueError(f"Duplicate episode: {seed}")
            rows[seed] = (row, shard["traces"][str(seed)])
    return rows


def audit_seeds(runs):
    with np.load(runs / "data/windows.npz") as dataset:
        excluded = set(dataset["seed"])
    known = json.loads((runs / "classic/split_audit.json").read_text(encoding="utf-8"))
    for groups in known["closed_loop_seeds"].values():
        for seeds in groups.values():
            excluded.update(seeds)
    test = {group: [seed for seed, _ in fixed_scenes(SimpleNamespace(
        split="recovery_test", archives=runs.parent), group)] for group in GROUPS}
    all_test = [seed for seeds in test.values() for seed in seeds]
    if len(set(all_test)) != 150 or excluded.intersection(all_test):
        raise ValueError("Recovery holdout overlaps development, training or an earlier test batch.")
    return test


def compare_test(runs, selection, candidate_dir="test_candidate", groups=GROUPS):
    recovery = runs / "recovery"
    all_seeds = audit_seeds(runs)
    seeds = {group: all_seeds[group] for group in groups}
    baseline_path, candidate_path = recovery / "test_baseline", recovery / candidate_dir
    baseline = summarize(runs, baseline_path, "recovery_test", groups)
    candidate = summarize(runs, candidate_path, "recovery_test", groups)
    compare_settings(baseline, candidate)
    winner = selection["winner"]
    if candidate["recovery"] != selection["trials"][winner]["recovery"]:
        raise ValueError("Candidate differs from the configuration frozen on development.")
    paired = {}
    for group in groups:
        before = trace_rows(baseline_path, group)
        after = trace_rows(candidate_path, group)
        if set(before) != set(seeds[group]) or before.keys() != after.keys():
            raise ValueError(f"Incomplete paired comparison: {group}")
        if group == "clean" and any(before[seed][1] != after[seed][1] for seed in before):
            raise ValueError("Clean action traces differ from the baseline.")
        paired[group] = {}
        for metric in METRICS:
            paired[group][metric] = {
                "gains": sum(not before[s][0][metric] and after[s][0][metric] for s in before),
                "losses": sum(before[s][0][metric] and not after[s][0][metric] for s in before),
            }
    return {"winner": winner, "baseline": baseline, "candidate": candidate, "seeds": seeds,
            "paired": paired, "identical_clean_traces": len(seeds.get("clean", ()))}


def compare_gain(runs):
    groups = ("reset210",)
    baseline = summarize(runs, runs / "dev_ensemble_hold", "validation", groups)
    trial = summarize(runs, runs / "recovery/dev_gain", "validation", groups)
    compare_settings(baseline, trial)
    before, after = baseline["groups"]["reset210"], trial["groups"]["reset210"]
    changes = [after[k] - before[k] for k in ("final90", "final95")]
    if min(changes) < 0 or max(changes) <= 0:
        raise ValueError("Gain variation did not pass the 90-step development guard.")
    selection = {"winner": "gain", "trials": {"gain": trial}}
    return compare_test(runs, selection, "test_gain", groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("phase", choices=("select", "test", "gain"))
    args = parser.parse_args()
    directory = args.runs / "recovery"
    selection_path = directory / "selection.json"
    if args.phase == "select":
        result = select(args.runs)
        with selection_path.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    elif args.phase == "gain":
        result = compare_gain(args.runs)
        (directory / "paired_gain_90.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    else:
        result = compare_test(args.runs, json.loads(selection_path.read_text(encoding="utf-8")))
        (directory / "paired_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["winner"])
