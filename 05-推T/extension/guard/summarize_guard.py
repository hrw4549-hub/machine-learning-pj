"""Recompute paired metrics and record outcomes at guarded decisions."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from evaluate_guard import METHODS, SEEDS, contact, protected

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import summarize, contrast, recompute

read, write_json, digest = contact.read, contact.write_json, contact.digest


def old_audit(archive):
    stages = {}
    for split in ("development", "confirmation"):
        counts = {"n": 0, "triggered": 0, "already_held95": 0}
        cases = []
        for p in sorted((archive / split).glob("shard*/*_geometry.json.gz")):
            geometry = read(p)
            counts["n"] += 1
            correction = geometry["recovery"]
            if correction is None:
                continue
            counts["triggered"] += 1
            if not protected(geometry["trace"][:correction["step"] - 1]):
                continue
            counts["already_held95"] += 1
            base = read(p.with_name(p.name.replace("_geometry.json.gz", "_baseline.json.gz")))
            assert geometry["initial_state"] == base["initial_state"]
            assert geometry["trace"][:correction["step"] - 1] == base["trace"][:correction["step"] - 1]
            cases.append({"seed": geometry["seed"], "step": correction["step"],
                          "coverage": correction["coverage"],
                          "geometry_final95": geometry["hold95"]["final"],
                          "act_only_final95": base["hold95"]["final"],
                          "geometry_final90": geometry["hold90"]["final"],
                          "act_only_final90": base["hold90"]["final"]})
        stages[split] = {**counts, "cases": cases}
    return stages


def minimum(row):
    return min(t["coverage"] for t in row["trace"][-10:])


def audit_pair(geometry, guard):
    assert geometry["initial_state"] == guard["initial_state"]
    blocked = guard["blocked_recoveries"]
    base, new = geometry["recovery"], guard["recovery"]
    for entry in blocked:
        i = entry["step"] - 1
        assert protected(guard["trace"][:i])
        assert entry["coverage"] == guard["trace"][i - 1]["coverage"]
        assert guard["trace"][i]["replan"] and guard["trace"][i]["phase"] == "act"
    if new:
        i = new["step"] - 1
        assert not protected(guard["trace"][:i])
        assert all(entry["step"] < new["step"] for entry in blocked)
    if not blocked:
        assert geometry["trace"] == guard["trace"] and base == new
        return None
    assert base is not None and base["step"] == blocked[0]["step"]
    assert base["coverage"] == blocked[0]["coverage"]
    prefix = base["step"] - 1
    assert geometry["trace"][:prefix] == guard["trace"][:prefix]
    return {"seed": guard["seed"], "first_blocked": blocked[0], "blocked_count": len(blocked),
            "later_recovery": new["step"] if new else None,
            "geometry_min10": minimum(geometry), "guard_min10": minimum(guard),
            "geometry_final95": geometry["hold95"]["final"], "guard_final95": guard["hold95"]["final"],
            "geometry_final90": geometry["hold90"]["final"], "guard_final90": guard["hold90"]["final"]}


def load(root, split):
    tables = {method: {} for method in METHODS}
    findings = []
    settings = None
    frozen = digest(root / "selection.json") if split == "confirmation" else None
    for p in sorted((root / split).glob("shard*/run.json")):
        manifest = read(p)
        if settings is None:
            settings = manifest["settings"]
        seeds = list(SEEDS[split])[manifest["shard"]::manifest["shards"]]
        assert (manifest["seeds"] == seeds and manifest["settings"] == settings
                and manifest["split"] == split and manifest["selection_sha256"] == frozen
                and manifest["methods"] == list(METHODS))
        rows = {}
        for seed in seeds:
            for method in METHODS:
                row = read(p.parent / f"{seed}_{method}.json.gz")
                if seed in tables[method] or row["seed"] != seed or row["condition"] != method:
                    raise ValueError(f"Incorrect rollout identity {seed}, {method}")
                tables[method][seed] = recompute(row)
                rows[method] = row
            result = audit_pair(rows["geometry"], rows["guard"])
            if result is not None:
                findings.append(result)
    if any(set(table) != set(SEEDS[split]) for table in tables.values()):
        raise ValueError("Incomplete paired evaluation")
    return tables, sorted(findings, key=lambda r: r["seed"]), settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=SEEDS, required=True)
    parser.add_argument("--old-contact", type=Path)
    args = parser.parse_args()
    root = args.root
    if args.old_contact is not None:
        write_json(root / "historical_audit.json", old_audit(args.old_contact))
    tables, changed, settings = load(root, args.split)
    profiles = {method: summarize(tables[method]) for method in METHODS}
    paired = contrast(tables["geometry"], tables["guard"])
    delta90, delta95 = [paired[name]["delta_rate"] for name in ("final90", "final95")]
    gate = min(delta90, delta95) >= 0 and max(delta90, delta95) > 0
    summary = {"profiles": profiles, "paired": paired, "settings": settings,
               "guarded_scenes": len(changed), "blocked_queries": sum(row["blocked_count"] for row in changed),
               "later_recoveries": sum(row["later_recovery"] is not None for row in changed),
               "affected_cases": changed, "adoption_gate": gate}
    write_json(root / f"{args.split}_summary.json", summary)
    if args.split == "development":
        choice = {"selected": "guard" if gate else None, "settings": settings}
        path = root / "selection.json"
        if path.exists() and read(path) != choice:
            raise ValueError("Existing selection differs")
        write_json(path, choice)
    print({name: [r["final95"], r["final90"], r["n"]] for name, r in profiles.items()},
          "affected", len(changed), "gate", gate)


if __name__ == "__main__":
    main()

