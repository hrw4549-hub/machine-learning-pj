"""Audit paired rollouts and freeze adoption on the development scenes."""
from __future__ import annotations

import argparse
from math import degrees, dist, pi
from pathlib import Path

from evaluate_recontact import GATE, RULE, SEEDS, contact, digest, inactive, write_json
from summarize import contrast, recompute, summarize

read = contact.read


def check_pair(current, candidate):
    trace = candidate["trace"]
    event = candidate["recontact"]
    if event is None:
        assert current["trace"] == trace
        assert current["continuation"] == candidate["continuation"]
        assert current["recovery"] == candidate["recovery"]
        return None
    start = event["step"] - 1
    end = event["last_step"]
    assert start < end < len(trace)
    assert current["trace"][:start] == trace[:start]
    assert current["trace"][start]["replan"]
    assert inactive(trace[:start], start + 1)
    assert event["coverage"] == trace[start - 1]["coverage"]
    assert event["contact_samples_before"] == trace[start - 1]["contact_samples"]
    assert event["contact_samples_added"] == trace[end - 1]["contact_samples"] - trace[start - 1]["contact_samples"]
    assert event["plan"]["push_m"] == RULE["push_m"]
    assert all(r["phase"] in ("recontact_approach", "recontact_push") for r in trace[start:end])
    assert not any(r["phase"].startswith("recontact_") for r in trace[end:])
    assert trace[end]["replan"] or trace[end]["hold"] or trace[end]["phase"] in ("approach", "push", "settle")
    before, after = trace[start - 1], trace[end - 1]
    return {
        "seed": candidate["seed"], "step": event["step"], "coverage": event["coverage"],
        "intervention_steps": end - start, "contact_samples_added": event["contact_samples_added"],
        "approach_contact_samples": sum(trace[i]["contact_samples"] - trace[i - 1]["contact_samples"]
                                        for i in range(start, end) if trace[i]["phase"] == "recontact_approach"),
        "push_steps": sum(r["phase"] == "recontact_push" for r in trace[start:end]),
        "reason": event["reason"], "post_maneuver_coverage": trace[end - 1]["coverage"],
        "block_displacement_mm": 1000 * dist(before["block_xyz"][:2], after["block_xyz"][:2]),
        "block_rotation_deg": degrees((after["yaw"] - before["yaw"] + pi) % (2 * pi) - pi),
        "recontact_first_hold90": candidate["hold90"]["first_hold_step"],
        "recontact_first_hold95": candidate["hold95"]["first_hold_step"],
        "current_peak": current["peak_coverage"], "recontact_peak": candidate["peak_coverage"],
        "current_min10": min(r["coverage"] for r in current["trace"][-10:]),
        "recontact_min10": min(r["coverage"] for r in trace[-10:]),
    }


def load(root, split, methods, selection_sha):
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
                            "methods": methods, "selection_sha256": selection_sha}
        for seed in seeds:
            rows = {}
            for method, table in tables.items():
                row = read(path.parent / f"{seed}_{method}.json.gz")
                assert seed not in table and row["seed"] == seed and row["condition"] == method
                table[seed] = recompute(row)
                rows[method] = row
                assert row["initial_state"] == rows[methods[0]]["initial_state"]
            case = check_pair(rows["current"], rows["recontact"])
            if case:
                cases.append(case)
    assert all(set(rows) == set(SEEDS[split]) for rows in tables.values())
    return tables, sorted(cases, key=lambda r: r["seed"]), settings


def old_audit(archive):
    rows = [read(path) for path in sorted((archive / "confirmation").glob("shard*/*_continuation.json.gz"))]
    assert len(rows) == 100
    cases = []
    for row in rows:
        trace = row["trace"]
        for index, step in enumerate(trace):
            previous_chunk = row["continuation"]
            if previous_chunk and previous_chunk["step"] == index + 1:
                continue
            if step["replan"] and inactive(trace[:index], index + 1):
                cases.append({"seed": row["seed"], "step": index + 1, "coverage": trace[index - 1]["coverage"],
                              "ever90": row["peak_coverage"] >= .90,
                              "final90": row["hold90"]["final"], "final95": row["hold95"]["final"]})
                break
    return {"n": len(rows), "never90": sum(r["peak_coverage"] < .90 for r in rows), "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=SEEDS, required=True)
    parser.add_argument("--old-stall", type=Path)
    args = parser.parse_args()
    root, split = args.root, args.split
    selection = root / "selection.json"
    methods = ["current", "recontact"]
    frozen = None
    if split == "confirmation":
        choice = read(selection)
        assert choice["selected"] == "recontact"
        frozen = digest(selection)
        methods.insert(0, "received")
    tables, cases, settings = load(root, split, methods, frozen)
    profiles = {name: summarize(rows) for name, rows in tables.items()}
    paired = {"recontact_vs_current": contrast(tables["current"], tables["recontact"])}
    effects = paired["recontact_vs_current"]
    deltas = [effects[metric]["delta_rate"] for metric in ("final90", "final95")]
    gate_passed = min(deltas) >= 0 and max(deltas) > 0
    if split == "development":
        choice = {"settings": settings, "gate": GATE, "gate_passed": gate_passed,
                  "selected": "recontact" if gate_passed else "current",
                  "terminal_counts": {name: {metric: r[metric] for metric in ("final90", "final95")}
                                      for name, r in profiles.items()}}
        if selection.exists() and read(selection) != choice:
            raise ValueError("Existing selection differs")
        if not selection.exists():
            write_json(selection, choice)
    else:
        assert settings == choice["settings"]
        paired["recontact_vs_received"] = contrast(tables["received"], tables["recontact"])
        paired["current_vs_received"] = contrast(tables["received"], tables["current"])
    result = {"split": split, "settings": settings, "profiles": profiles, "paired": paired,
              "gate_passed": gate_passed, "selected": choice["selected"], "selection_sha256": digest(selection),
              "verified_paired_initial_states": len(tables[methods[0]]), "cases": cases}
    if args.old_stall:
        write_json(root / "historical_audit.json", old_audit(args.old_stall))
    write_json(root / f"{split}_summary.json", result)
    print({name: [r["final90"], r["final95"], r["n"]] for name, r in profiles.items()},
          "attempts", len(cases), "contacts", sum(r["contact_samples_added"] > 0 for r in cases),
          "gate", gate_passed)


if __name__ == "__main__":
    main()
