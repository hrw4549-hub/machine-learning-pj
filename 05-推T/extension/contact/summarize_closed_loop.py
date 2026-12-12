"""Audit the paired Panda evaluation and apply the frozen selection rules."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
import sys

from evaluate_contact import BRANCH_STEPS, METHODS, SEEDS, WEIGHT_SHA, digest, is_plateau, read, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import contrast, recompute, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=SEEDS, required=True)
    args = parser.parse_args()
    root = args.root
    stage = root / args.split
    decision_path = root / "selection.json"
    decision_sha = digest(decision_path) if args.split == "confirmation" else None
    rows = {name: {} for name in METHODS}
    config = None
    recoveries = []
    for manifest in sorted(stage.glob("shard*/run.json")):
        run = read(manifest)
        seeds = list(SEEDS[args.split])[run["shard"]::run["shards"]]
        if (run["split"] != args.split or run["seeds"] != seeds or run["weights_sha256"] != WEIGHT_SHA
                or run["methods"] != list(METHODS) or run["selection_sha256"] != decision_sha):
            raise ValueError(f"Unexpected rollout manifest at {manifest}")
        common = {k: v for k, v in run.items() if k not in {"shard", "seeds"}}
        if config is not None and common != config:
            raise ValueError(f"Rollout settings differ at {manifest}")
        config = common
        for seed in seeds:
            records = {name: read(manifest.parent / f"{seed}_{name}.json.gz") for name in METHODS}
            for name, row in records.items():
                if seed in rows[name] or row["seed"] != seed or row["condition"] != name:
                    raise ValueError(f"Rollout mistaken for {name} at {seed}")
                rows[name][seed] = recompute(row)
            baseline, geometry = records["baseline"], records["geometry"]
            assert baseline["initial_state"] == geometry["initial_state"] and baseline["recovery"] is None
            recovery = geometry["recovery"]
            if recovery is None:
                assert baseline["trace"] == geometry["trace"]
                continue
            prefix = recovery["step"] - 1
            bt, gt = baseline["trace"], geometry["trace"]
            assert bt[:prefix] == gt[:prefix]
            assert bt[prefix]["replan"] and not gt[prefix]["replan"]
            assert recovery["coverage"] == gt[prefix - 1]["coverage"]
            assert .90 <= recovery["coverage"] < .955 and is_plateau(gt, recovery["step"])
            end = prefix + BRANCH_STEPS
            assert all(t["phase"] in {"approach", "push", "settle"} for t in gt[prefix:end])
            assert all(t["phase"] in {"act", "hold"} for t in gt[end:])
            recoveries.append({"seed": seed, "step": recovery["step"], "initial_coverage": recovery["coverage"],
                               "recovery_end_min10": min(t["coverage"] for t in gt[end - 10:end]),
                               "baseline_same_window_min10": min(t["coverage"] for t in bt[end - 10:end]),
                               "final95": rows["geometry"][seed]["final95"],
                               "baseline_final95": rows["baseline"][seed]["final95"],
                               "final90": rows["geometry"][seed]["final90"],
                               "baseline_final90": rows["baseline"][seed]["final90"],
                               "failure": geometry["recovery_failure"],
                               "push_depth_m": recovery["plan"]["push_m"]})
    expected = set(SEEDS[args.split])
    if any(set(table) != expected for table in rows.values()):
        raise ValueError("Evaluation is incomplete")
    profiles = {name: summarize(table) for name, table in rows.items()}
    effects = contrast(rows["baseline"], rows["geometry"])
    base, geom = (profiles[name] for name in METHODS)
    if args.split == "development":
        selected = ("geometry" if geom["final95"] >= base["final95"] + 3 and geom["final90"] >= base["final90"]
                    else None)
        decision = {"selected": selected, "final95_delta": geom["final95"] - base["final95"],
                    "final90_delta": geom["final90"] - base["final90"],
                    "source_sha256": config["source_sha256"]}
        if decision_path.exists() and read(decision_path) != decision:
            raise ValueError("Development freeze differs")
        write_json(decision_path, decision)
        print("Selected:", selected)
    elif read(decision_path)["source_sha256"] != config["source_sha256"]:
        raise ValueError("Confirmation sources differ from frozen development sources")
    report = {"profiles": profiles, "paired": effects, "protocol": config,
              "recovery": {"count": len(recoveries), "hold95_at_end_of_recovery": sum(
                            r["recovery_end_min10"] >= .95 for r in recoveries),
                           "mean_window_min10_delta": mean(r["recovery_end_min10"] - r["baseline_same_window_min10"]
                                                          for r in recoveries) if recoveries else None,
                           "cases": sorted(recoveries, key=lambda r: r["seed"])}}
    write_json(root / f"{args.split}_summary.json", report)
    print({k: (v["final95"], v["final90"], v["n"]) for k, v in profiles.items()}, "triggers:", len(recoveries))


if __name__ == "__main__":
    main()

