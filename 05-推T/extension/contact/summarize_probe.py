"""Recompute branch outcomes and the Panda correction-data gate."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from probe_contacts import BRANCH_STEPS, GAIN, MIN_INITIAL_GAIN, SUCCESS, WEIGHT_SHA, digest, read, terminal, write_json


def load_results(source):
    rows = {}
    shared = None
    manifests = sorted(source.glob("shard*/run.json"))
    if len(manifests) != 8:
        raise ValueError("Expected all eight source shards")
    for manifest in manifests:
        configuration = read(manifest)
        if configuration["weights_sha256"] != WEIGHT_SHA or configuration["steps"] != BRANCH_STEPS:
            raise ValueError(f"Unexpected setup at {manifest}")
        common = {k: v for k, v in configuration.items()
                  if k not in {"seed_shard", "seeds", "source_probe_sha256", "input_sha256"}}
        if shared is not None and shared != common:
            raise ValueError(f"Shards disagree at {manifest}")
        shared = common
        for seed in configuration["seeds"]:
            path = manifest.parent / f"{seed}.json.gz"
            row = read(path)
            if row["seed"] != seed or seed in rows:
                raise ValueError(f"Invalid shard inventory at {path}")
            rows[seed] = row
    if set(rows) != set(range(756000, 756056)):
        raise ValueError("Incomplete source episodes")
    return rows


def summarize(rows):
    examples = []
    branch_counts = Counter()
    cases = []
    for seed, row in sorted(rows.items()):
        for case in row["cases"]:
            before = case["initial_coverage"]
            ref = case["reference_end_min10"]
            assert len(case["reference_trace"]) == BRANCH_STEPS
            assert ref == terminal(case["reference_trace"])
            usable = []
            for i, branch in enumerate(case["pushes"]):
                trace = branch["trace"]
                after = terminal(trace)
                assert len(trace) == BRANCH_STEPS
                assert after == branch["end_min10"]
                assert trace[0]["pre_coverage"] == before
                assert [t["step"] for t in trace] == list(range(1, BRANCH_STEPS + 1))
                contacts = sum(row["contact_samples"] for row in trace if row["phase"] == "push")
                assert contacts == branch["contact_samples"]
                accepted = (after >= SUCCESS and after - ref >= GAIN
                            and after - before >= MIN_INITIAL_GAIN and contacts > 0)
                assert accepted == branch["usable"]
                branch_counts["total"] += 1
                branch_counts["made_contact_in_push"] += contacts > 0
                branch_counts["final95"] += after >= SUCCESS
                branch_counts["final90"] += after >= .90
                branch_counts["usable"] += accepted
                if branch["failure"]:
                    branch_counts[branch["failure"]] += 1
                if accepted:
                    usable.append((after, i))
            winner = max(usable, default=(0., None), key=lambda item: (item[0], -item[1]))
            if usable:
                index = winner[1]
                examples.append({"seed": seed, "step": case["step"], "branch_index": index,
                                 "initial_coverage": before, "reference_end_min10": ref,
                                 "push_end_min10": winner[0], "plateau": case["plateau"],
                                 "edge": case["pushes"][index]["plan"]["edge"],
                                 "depth_mm": 1000 * case["pushes"][index]["plan"]["push_m"]})
            top = case["pushes"][0] if case["pushes"] else None
            best = max((item["end_min10"] for item in case["pushes"]), default=None)
            cases.append({"seed": seed, "step": case["step"], "plateau": case["plateau"],
                          "initial": before, "reference": ref, "top": top["end_min10"] if top else None,
                          "best": best, "usable": bool(usable), "top_usable": bool(top and top["usable"]),
                          "best_gain": best - ref if best is not None else None,
                          "top_gain": top["end_min10"] - ref if top else None})
    scene_count = len({item["seed"] for item in examples})
    planned = [case for case in cases if case["top"] is not None]
    return {
        "source_scenes": len(rows), "cases": len(cases), "scenes_with_cases": len({r["seed"] for r in cases}),
        "cases_with_candidates": len(planned),
        "plateau_cases": sum(case["plateau"] for case in cases),
        "plateau_usable_cases": sum(case["plateau"] and case["usable"] for case in cases),
        "reference_final95": sum(case["reference"] >= SUCCESS for case in cases),
        "top_ranked_final95": sum(case["top"] >= SUCCESS for case in planned),
        "best_branch_final95": sum(case["best"] >= SUCCESS for case in planned),
        "top_ranked_usable": sum(case["top_usable"] for case in cases),
        "usable_cases": len(examples),
        "usable_scenes": scene_count, "branches": dict(branch_counts),
        "train_gate": bool(scene_count >= 10 and len(examples) / len(cases) >= .20),
        "mean_top_gain": mean(case["top_gain"] for case in planned) if planned else None,
        "mean_best_gain": mean(case["best_gain"] for case in planned) if planned else None,
        "examples": examples, "case_results": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(load_results(args.source))
    summary["manifest_sha256"] = {p.parent.name: digest(p) for p in sorted(args.source.glob("shard*/run.json"))}
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "probe_summary.json", summary)
    print({key: value for key, value in summary.items() if key not in {"case_results", "examples", "manifest_sha256"}})


if __name__ == "__main__":
    main()

