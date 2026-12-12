"""Audit the reset experiment and measure recovery from post-event observations."""
from __future__ import annotations

import argparse
from collections import Counter
from math import dist
from pathlib import Path
from statistics import mean, median

from evaluate_disturbance import AFTER_STEP, HORIZON, METHODS, SEEDS, contact, write_json
from evaluate import metrics
from summarize import contrast, recompute, summarize

read = contact.read


def audit(seed, rows):
    first = rows[METHODS[0]]
    assert all(row["initial_state"] == first["initial_state"] for row in rows.values())
    details = {}
    event_first = None
    for label in ("received", "current"):
        clean, injected = (rows[f"{label}_{suffix}"] for suffix in ("clean", "reset"))
        trace = injected["trace"]
        assert trace[:AFTER_STEP] == clean["trace"][:AFTER_STEP], (seed, label, "prefix")
        event = injected["disturbance"]
        assert event["after_step"] == AFTER_STEP
        assert event["block_before"] == trace[AFTER_STEP - 1]["block_xyz"]
        assert event["coverage_before"] == trace[AFTER_STEP - 1]["coverage"]
        if event_first is None:
            event_first = event
        for field in ("block_after", "rotation_after", "offset_xy", "coverage_after"):
            assert event[field] == event_first[field], (seed, field)
        post = [step["coverage"] for step in trace[AFTER_STEP:]]
        holds = {f"hold{int(level * 100)}": metrics(post, level) for level in (.90, .95)}
        assert all(record["final"] == injected[key]["final"] for key, record in holds.items())
        shift = dist(event["block_before"][:2], event["block_after"][:2])
        details[label] = {"coverage_before": event["coverage_before"], "xy_shift_mm": shift * 1000,
                          "terminal_coverage": injected["final_coverage"], **holds}
    return {"seed": seed, "reset_xy": event_first["block_after"][:2], "offset_xy": event_first["offset_xy"],
            "reset_coverage": event_first["coverage_after"], **details}


def read_runs(root):
    manifests = sorted(root.glob("shard*/run.json"))
    tables = {name: {} for name in METHODS}
    scenes = []
    settings = None
    for path in manifests:
        run = read(path)
        if settings is None:
            settings = run["settings"]
        seeds = list(SEEDS[run["shard"]::len(manifests)])
        assert run == {"settings": settings, "shards": len(manifests), "shard": run["shard"], "seeds": seeds}
        assert run["settings"]["methods"] == list(METHODS)
        for seed in seeds:
            rows = {}
            for condition in METHODS:
                row = read(path.parent / f"{seed}_{condition}.json.gz")
                assert row["seed"] == seed and row["condition"] == condition and seed not in tables[condition]
                tables[condition][seed] = recompute(row)
                rows[condition] = row
            scenes.append(audit(seed, rows))
    assert all(set(table) == set(SEEDS) for table in tables.values())
    return settings, tables, sorted(scenes, key=lambda r: r["seed"])


def recovery_stats(scenes, method):
    result = {"mean_coverage_before": mean(row[method]["coverage_before"] for row in scenes),
              "mean_xy_shift_mm": mean(row[method]["xy_shift_mm"] for row in scenes),
              "meaningful_reset_count": sum(row[method]["xy_shift_mm"] >= 20
                                            or row[method]["coverage_before"] - row["reset_coverage"] >= .10
                                            for row in scenes)}
    for key in ("hold90", "hold95"):
        events = [row[method][key] for row in scenes]
        steps = [event["first_hold_step"] for event in events if event["success"]]
        result[key] = {"post_success": len(steps), "terminal": sum(event["final"] for event in events),
                       "median_elapsed_steps_among_post_successes": median(steps) if steps else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    settings, tables, scenes = read_runs(args.root)
    comparisons = {
        "reset_effect_received": contrast(tables["received_clean"], tables["received_reset"]),
        "reset_effect_current": contrast(tables["current_clean"], tables["current_reset"]),
        "controller_effect_under_reset": contrast(tables["received_reset"], tables["current_reset"]),
        "controller_effect_clean": contrast(tables["received_clean"], tables["current_clean"]),
    }
    recovery = {method: recovery_stats(scenes, method) for method in ("received", "current")}
    both = {}
    for metric in ("hold90", "hold95"):
        deltas = [row["current"][metric]["first_hold_step"] - row["received"][metric]["first_hold_step"]
                  for row in scenes if row["current"][metric]["success"] and row["received"][metric]["success"]]
        both[metric] = {"n": len(deltas), "mean_step_difference": mean(deltas) if deltas else None}
    # The full-horizon first-hold statistic may include time before the intervention.
    profiles = {method: {name: value for name, value in summarize(table).items() if name not in ("hold90", "hold95")}
                for method, table in tables.items()}
    terminal = {name: {metric: paired[metric] for metric in ("final90", "final95")}
                for name, paired in comparisons.items()}
    count_offsets = Counter(str(tuple(row["offset_xy"])) for row in scenes)
    result = {"n": len(scenes), "settings": settings, "post_steps": HORIZON - AFTER_STEP,
              "reset_placements": dict(count_offsets), "mean_reset_coverage": mean(r["reset_coverage"] for r in scenes),
              "profiles": profiles, "paired_terminal": terminal, "recovery": recovery,
              "paired_post_recovery_steps": both, "scenes": scenes}
    write_json(args.root / "summary.json", result)
    print({"terminal_counts_90_95": {key: [s["final90"], s["final95"]] for key, s in profiles.items()},
           "post_recovery": recovery, "reset_placements": dict(count_offsets)})


if __name__ == "__main__":
    main()
