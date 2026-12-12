"""Verify paired trajectories, freeze the development choice, and summarize test effects."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

from evaluate_stall import GATE, SEEDS, STALL, continuation, contact, digest, write_json
from summarize import contrast, recompute, summarize

read = contact.read


def check_continuation(guard, candidate):
    trace = candidate["trace"]
    event = candidate["continuation"]
    if not event:
        assert trace == guard["trace"]
        return None
    index = event["step"] - 1
    length = event["chunk_steps"]
    assert trace[:index] == guard["trace"][:index]
    assert event["coverage"] == trace[index - 1]["coverage"]
    assert continuation(trace[:index], event["step"]) == length == STALL["chunk_steps"]
    assert trace[index]["replan"] and guard["trace"][index]["replan"]
    steps = trace[index:index + length]
    executed = next((offset for offset, row in enumerate(steps) if row["hold"]), length)
    assert not any(row["replan"] for row in steps[1:executed])
    return {"seed": guard["seed"], **event,
            "executed_chunk_steps": executed,
            "guard_peak": guard["peak_coverage"], "candidate_peak": candidate["peak_coverage"],
            "guard_final90": guard["hold90"]["final"], "candidate_final90": candidate["hold90"]["final"],
            "guard_final95": guard["hold95"]["final"], "candidate_final95": candidate["hold95"]["final"]}


def load(root, split, methods, frozen):
    tables = {method: {} for method in methods}
    cases = []
    settings = None
    manifests = sorted((root / split).glob("shard*/run.json"))
    for path in manifests:
        manifest = read(path)
        if settings is None:
            settings = manifest["settings"]
        seeds = list(SEEDS[split])[manifest["shard"]::manifest["shards"]]
        assert manifest == {"settings": settings, "split": split, "seeds": seeds,
                            "shard": manifest["shard"], "shards": len(manifests),
                            "methods": methods, "selection_sha256": frozen}
        for seed in seeds:
            rows = {}
            for method, table in tables.items():
                row = read(path.parent / f"{seed}_{method}.json.gz")
                assert seed not in table and row["seed"] == seed and row["condition"] == method
                table[seed] = recompute(row)
                rows[method] = row
                assert row["initial_state"] == rows[methods[0]]["initial_state"]
            if "continuation" in rows:
                case = check_continuation(rows["guard"], rows["continuation"])
                if case is not None:
                    cases.append(case)
    assert all(set(rows) == set(SEEDS[split]) for rows in tables.values())
    return tables, sorted(cases, key=lambda row: row["seed"]), settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=SEEDS, required=True)
    args = parser.parse_args()
    root, split = args.root, args.split
    choice_path = root / "selection.json"
    frozen = None
    methods = ["guard", "continuation"]
    if split == "confirmation":
        choice = read(choice_path)
        frozen = digest(choice_path)
        methods = ["received", "guard"]
        if choice["selected"] == "continuation":
            methods.append("continuation")
    tables, cases, settings = load(root, split, methods, frozen)
    profiles = {}
    for name, rows in tables.items():
        profiles[name] = summarize(rows)
        for threshold in ("90", "95"):
            first = [row[f"first{threshold}"] for row in rows.values() if row[f"final{threshold}"]]
            profiles[name][f"mean_first_hold_step_among_terminal_successes{threshold}"] = mean(first) if first else None
    gains = {}
    if "continuation" in methods:
        gains["continuation_vs_guard"] = contrast(tables["guard"], tables["continuation"])
        paired = gains["continuation_vs_guard"]
        deltas = [paired[metric]["delta_rate"] for metric in ("final90", "final95")]
        gate = min(deltas) >= 0 and max(deltas) > 0
    if split == "development":
        choice = {"selected": "continuation" if gate else "guard", "gate": GATE, "gate_passed": gate,
                  "development_terminal_counts": {
                      name: {metric: p[metric] for metric in ("final90", "final95")}
                      for name, p in profiles.items()},
                  "settings": settings}
        if choice_path.exists() and read(choice_path) != choice:
            raise ValueError("Existing selection differs")
        if not choice_path.exists():
            write_json(choice_path, choice)
    else:
        assert settings == choice["settings"]
        gains["guard_vs_received"] = contrast(tables["received"], tables["guard"])
        if "continuation" in methods:
            gains["continuation_vs_received"] = contrast(tables["received"], tables["continuation"])
    result = {"split": split, "settings": settings, "profiles": profiles, "paired": gains,
              "selected_on_development": choice["selected"], "selection_sha256": digest(choice_path),
              "continuation_cases": cases, "verified_paired_initial_states": len(tables[methods[0]])}
    write_json(root / f"{split}_summary.json", result)
    print({name: [p["final90"], p["final95"], p["n"]] for name, p in profiles.items()},
          "continuations:", len(cases), "development selection:", choice["selected"])


if __name__ == "__main__":
    main()
