"""Verify archived rollouts, select on development only, and report paired effects."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from statistics import mean


SEEDS = {"reproduction": range(753000, 753020), "dev": range(754000, 754030),
         "test": range(755000, 755100)}
METRICS = ("hold90", "final90", "hold95", "final95")


def read_json(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def recompute(row):
    trace = row["trace"]
    assert row["steps"] == len(trace) == 300
    assert [r["step"] for r in trace] == list(range(1, 301))
    coverages = [r["coverage"] for r in trace]
    assert all(math.isfinite(x) and 0 <= x <= 1 for x in coverages)
    result = {}
    for name, threshold in [("hold90", 0.90), ("hold95", 0.95)]:
        windows = [all(x >= threshold for x in coverages[i : i + 10]) for i in range(291)]
        first = windows.index(True) + 10 if any(windows) else None
        assert row[name]["success"] == bool(first)
        assert row[name]["final"] == windows[-1]
        assert row[name]["first_hold_step"] == first
        result.update({name: bool(first), "final" + name[-2:]: windows[-1],
                       "first" + name[-2:]: first})
    assert row["policy_queries"] == sum(step["replan"] for step in trace)
    assert row["final_coverage"] == coverages[-1]
    assert row["peak_coverage"] == max(coverages)
    return {**result, "initial_state": row["initial_state"], "peak_coverage": max(coverages),
            "final_coverage": coverages[-1], "policy_queries": row["policy_queries"],
            "elapsed_rollout_s": row["elapsed_rollout_s"]}


def load_stage(directory):
    manifests = sorted(directory.glob("shard*/run.json"))
    if not manifests:
        raise ValueError(f"Missing shards in {directory}")
    methods = {}
    signature = None
    for manifest in manifests:
        run = read_json(manifest)
        partial_sig = {k: v for k, v in run.items() if k not in {"seeds", "shard"}}
        if signature is not None and partial_sig != signature:
            raise ValueError(f"Mismatched shard plan {manifest}")
        signature = partial_sig
        for method in run["conditions"]:
            rows = methods.setdefault(method, {})
            for seed in run["seeds"]:
                if seed in rows:
                    raise ValueError(f"Duplicate seed for {method}: {seed}")
                row = read_json(manifest.parent / f"{seed}_{method}.json.gz")
                assert row["seed"] == seed and row["condition"] == method
                rows[seed] = recompute(row)
    assert len(manifests) == signature["shards"]
    expected_seeds = set(SEEDS[signature["split"]])
    initial = {}
    for rows in methods.values():
        assert set(rows) == expected_seeds, "Incomplete or unexpected seed set"
        for seed, row in rows.items():
            assert initial.setdefault(seed, row["initial_state"]) == row["initial_state"], (
                f"Paired initial state differs at {seed}")
    return signature, methods


def summarize(rows):
    profile = {}
    for suffix, threshold in [("90", 0.90), ("95", 0.95)]:
        counts = Counter()
        for row in rows.values():
            if row["final" + suffix]:
                counts["held_at_end"] += 1
            elif row["hold" + suffix]:
                counts["held_then_lost"] += 1
            elif row["peak_coverage"] >= threshold:
                counts["reached_not_held"] += 1
            else:
                counts["never_reached"] += 1
        profile[suffix] = dict(counts)
    return {"n": len(rows), **{name: sum(r[name] for r in rows.values()) for name in METRICS},
            "mean_peak_coverage": mean(r["peak_coverage"] for r in rows.values()),
            "mean_final_coverage": mean(r["final_coverage"] for r in rows.values()),
            "mean_policy_queries": mean(r["policy_queries"] for r in rows.values()),
            "mean_rollout_seconds": mean(r["elapsed_rollout_s"] for r in rows.values()),
            "failures": profile}


def contrast(baseline, candidate):
    paired = {}
    seeds = sorted(baseline)
    n = len(seeds)
    for name in METRICS:
        d = [int(candidate[s][name]) - int(baseline[s][name]) for s in seeds]
        up, down = d.count(1), d.count(-1)
        discordant = up + down
        rng = Random(542)
        samples = sorted(sum(rng.choices(d, k=n)) / n for _ in range(10000))
        p = min(1, 2 * sum(math.comb(discordant, i) for i in range(min(up, down) + 1)) / 2**discordant)
        paired[name] = {"delta_rate": (up - down) / n, "improved": up, "regressed": down,
                        "bootstrap_ci95": [samples[250], samples[9749]], "mcnemar_exact_p": p,
                        "improved_seeds": [s for s, change in zip(seeds, d) if change == 1],
                        "regressed_seeds": [s for s, change in zip(seeds, d) if change == -1]}
    for suffix in ["90", "95"]:
        key = "first" + suffix
        both = [s for s in seeds if baseline[s][key] is not None and candidate[s][key] is not None]
        paired["first_hold" + suffix] = {"common_success_n": len(both), "mean_step_difference":
            mean(candidate[s][key] - baseline[s][key] for s in both) if both else None}
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--reference", type=Path, help="Teammate primary Panda JSONL.GZ archive")
    args = parser.parse_args()
    histories = []
    methods = {}
    for directory in args.directories:
        signature, rows = load_stage(directory)
        shared = {k: v for k, v in signature.items() if k not in {"conditions", "shards"}}
        if histories:
            assert shared == histories[0]
        histories.append(shared)
        assert not (methods.keys() & rows.keys()), "Overlapping condition names"
        methods.update(rows)
    split = histories[0]["split"]
    baseline = methods["fixed4"]
    for rows in methods.values():
        assert all(row["initial_state"] == baseline[s]["initial_state"] for s, row in rows.items())
    summary = {name: summarize(rows) for name, rows in methods.items()}
    paired = {name: contrast(baseline, rows) for name, rows in methods.items() if name != "fixed4"}
    limit_contrasts = {key: contrast(methods[key[:-4]], rows) for key, rows in methods.items()
                       if key.endswith("_cap") and key[:-4] in methods}
    result = {"split": split, "methods": summary, "versus_fixed4": paired,
              "cap_vs_same_execution_length": limit_contrasts}
    if split == "test":
        if args.selection is None or digest(args.selection) != histories[0]["selection_sha256"]:
            raise ValueError("Test summary requires the original selection file")
        selection = read_json(args.selection)
        effect = paired[selection["selected"]]
        result["acceptance"] = {"target_final95_gain_met": effect["final95"]["delta_rate"] >= .10,
                                "final90_guard_met": effect["final90"]["delta_rate"] >= 0,
                                "final95_interval_excludes_zero": effect["final95"]["bootstrap_ci95"][0] > 0}
    if args.reference:
        if split != "reproduction":
            raise ValueError("Archived comparison is only valid on the reproduction split")
        with gzip.open(args.reference, "rt", encoding="utf-8") as stream:
            archive = {r["seed"]: r for r in map(json.loads, stream)}
        assert set(archive) == set(baseline)
        other = {}
        pose_difference = []
        for seed, r in archive.items():
            values = [step["coverage"] for step in r["trace"]]
            other[seed] = {"peak_coverage": max(values), "final_coverage": values[-1],
                           "policy_queries": 75, "elapsed_rollout_s": 0.0}
            for suffix, threshold in [("90", .90), ("95", .95)]:
                windows = [min(values[i:i + 10]) >= threshold for i in range(291)]
                other[seed].update({"hold" + suffix: any(windows), "final" + suffix: windows[-1],
                                    "first" + suffix: windows.index(True) + 10 if any(windows) else None})
            pose_difference.append(math.dist(r["initial_state"]["block_xyz"], baseline[seed]["initial_state"]["block_xyz"]))
        archived_summary = summarize(other)
        del archived_summary["mean_rollout_seconds"]
        result["archive_comparison"] = {"archived": archived_summary, "local_vs_archive": contrast(other, baseline),
                                        "max_initial_block_position_difference_m": max(pose_difference)}
    if args.freeze:
        if split != "dev":
            raise ValueError("Selection must use the development split")
        best = max((m for m in summary if summary[m]["final90"] >= summary["fixed4"]["final90"]),
                   key=lambda m: (summary[m]["final95"], summary[m]["final90"],
                                  summary[m]["mean_final_coverage"], -summary[m]["mean_policy_queries"],
                                  m == "fixed4"))
        result["development_leader"] = best
        if summary[best]["final95"] > summary["fixed4"]["final95"]:
            selection = {"selected": best, "method": summary[best], "baseline": summary["fixed4"],
                         "development_runs": [str(d.resolve()) for d in args.directories],
                         "development_signature": histories[0]}
            with args.freeze.open("x", encoding="utf-8") as f:
                json.dump(selection, f, ensure_ascii=False, indent=2)
                f.write("\n")
            result["selection_frozen"] = best
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items()
                      if k not in {"versus_fixed4", "cap_vs_same_execution_length"}}, indent=2))


if __name__ == "__main__":
    main()
