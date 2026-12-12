"""Verify paired rollouts, report label-window effects, and gate confirmation."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

from evaluate_windows import METHODS, SEEDS, digest, read, write_json
from summarize import contrast, recompute, summarize


def load_stage(root, split):
    tables = {method: {} for method in METHODS}
    recoveries = []
    config = None
    manifests = sorted((root / split).glob("shard*/run.json"))
    for path in manifests:
        run = read(path)
        expected = list(SEEDS[split])[run["shard"]::run["shards"]]
        if run["split"] != split or run["seeds"] != expected or run["methods"] != list(METHODS):
            raise ValueError(f"Unexpected rollout inventory at {path}")
        common = {k: v for k, v in run.items() if k not in {"shard", "seeds"}}
        if config is not None and common != config:
            raise ValueError(f"Incompatible settings at {path}")
        config = common
        for seed in expected:
            pair = {}
            for method in METHODS:
                row = read(path.parent / f"{seed}_{method}.json.gz")
                if seed in tables[method] or row["seed"] != seed or row["condition"] != method:
                    raise ValueError(f"Incorrect result identity for {seed}, {method}")
                tables[method][seed] = recompute(row)
                pair[method] = row
            base = pair["geometry"]
            prefix = base["recovery"]["step"] - 1 if base["recovery"] else base["steps"]
            options = {}
            for method, row in pair.items():
                assert row["initial_state"] == base["initial_state"]
                assert row["trace"][:prefix] == base["trace"][:prefix]
                if row["recovery"] is None:
                    assert base["recovery"] is None
                    continue
                assert row["recovery"]["step"] == base["recovery"]["step"]
                assert row["recovery"]["coverage"] == base["recovery"]["coverage"]
                options[method] = {"plan": row["recovery"]["plan"],
                                   "recovery_final10_min": min(t["coverage"] for t in row["trace"][prefix + 22:prefix + 32]),
                                   "final_min10": min(t["coverage"] for t in row["trace"][-10:]),
                                   "final95": row["hold95"]["final"], "final90": row["hold90"]["final"]}
            if options:
                recoveries.append({"seed": seed, "step": prefix + 1, "initial_coverage": base["recovery"]["coverage"],
                                   "methods": options})
    if any(set(table) != set(SEEDS[split]) for table in tables.values()):
        raise ValueError("The paired evaluation is incomplete")
    return tables, sorted(recoveries, key=lambda r: r["seed"]), config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=SEEDS, required=True)
    args = parser.parse_args()
    root = args.root
    tables, recoveries, config = load_stage(root, args.split)
    profiles = {method: summarize(rows) for method, rows in tables.items()}
    effects = {f"{base}_to_{candidate}": contrast(tables[base], tables[candidate])
               for base, candidate in combinations(METHODS, 2)}
    selection_path = root / "selection.json"
    if args.split == "development":
        accepted = all(profiles["long"]["final95"] >= profiles[control]["final95"] + 2
                       and profiles["long"]["final90"] >= profiles[control]["final90"]
                       for control in ("geometry", "short"))
        selection = {"selected": "long" if accepted else None, "weights_sha256": config["weights_sha256"],
                     "code_sha256": config["code_sha256"]}
        if selection_path.exists() and read(selection_path) != selection:
            raise ValueError("Existing frozen selection differs")
        write_json(selection_path, selection)
        print("Selected:", selection["selected"])
    elif config["selection_sha256"] != digest(selection_path):
        raise ValueError("Confirmation results used a different selection")
    result = {"profiles": profiles, "paired": effects, "protocol": config, "recovery_cases": recoveries}
    write_json(root / f"{args.split}_summary.json", result)
    print({method: (r["final95"], r["final90"], r["n"]) for method, r in profiles.items()},
          "triggers:", len(recoveries))


if __name__ == "__main__":
    main()

