"""Cross-check development controller changes against original trajectories."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path


def load(directory, method, seeds):
    rows = {}
    for path in directory.glob(f"shard*/*_{method}.json.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            row = json.load(stream)
        assert row["seed"] not in rows
        rows[row["seed"]] = row
    assert set(rows) == set(seeds)
    return rows


def check_prefix(baseline, changed, active):
    count = 0
    for seed, row in changed.items():
        other = baseline[seed]
        assert row["initial_state"] == other["initial_state"]
        for i, state in enumerate(row["trace"]):
            if active(state):
                count += 1
                break
            assert state == other["trace"][i], (seed, i + 1)
    return count


def check_settle(settle_rows):
    cycles = []
    for row in settle_rows.values():
        last = None
        enters = exits = 0
        anchor = None
        for step in row["trace"]:
            if step["horizon"] == 0:
                assert last is not None and not step["replan"]
                if last["horizon"] != 0:
                    assert last["coverage"] >= .955
                    anchor = last["tip_xyz"][:2]
                    enters += 1
                else:
                    assert last["coverage"] >= .95
                assert math.dist(anchor, step["target_xy"]) < 1e-12
            elif last is not None and last["horizon"] == 0:
                assert last["coverage"] < .95 and step["replan"]
                exits += 1
            last = step
        cycles.append({"seed": row["seed"], "entries": enters, "exits": exits})
    return cycles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--caps", type=Path, required=True)
    parser.add_argument("--settle", type=Path, required=True)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dev_seeds = range(754000, 754030)
    baseline = load(args.dev, "fixed4", dev_seeds)
    assert check_prefix(baseline, load(args.settle, "fixed4", dev_seeds), lambda row: False) == 0
    adapted = load(args.dev, "adaptive", dev_seeds)
    switches = check_prefix(baseline, adapted, lambda row: row["horizon"] == 1)
    cap_activations = {}
    for method, control in [("fixed4_cap", baseline), ("fixed1_cap", load(args.dev, "fixed1", dev_seeds)),
                            ("adaptive_cap", adapted)]:
        cap_rows = load(args.caps, method, dev_seeds)
        cap_activations[method] = check_prefix(control, cap_rows, lambda row: row["cap_m"] is not None)
        for row in cap_rows.values():
            tip = row["initial_state"]["tip_xyz"]
            for step in row["trace"]:
                if step["cap_m"] is not None:
                    assert math.dist(tip[:2], step["target_xy"]) <= .004000001
                tip = step["tip_xyz"]
    settle_rows = load(args.settle, "fixed4_settle", dev_seeds)
    settle_activations = check_prefix(baseline, settle_rows, lambda row: row["horizon"] == 0)
    cycles = check_settle(settle_rows)
    assert sum(c["entries"] > 0 for c in cycles) == settle_activations
    result = {"baseline_trajectory_exact_matches": len(baseline),
              "adaptive_switch_scenes": switches, "cap_scenes": cap_activations,
              "settle_active_scenes": settle_activations, "settle_cycles": cycles,
              "treatment_prefix_matches": len(baseline), "all_controls_verified": True}
    if args.test:
        test_seeds = range(755000, 755100)
        test_base = load(args.test, "fixed4", test_seeds)
        test_settle = load(args.test, "fixed4_settle", test_seeds)
        activated = check_prefix(test_base, test_settle, lambda row: row["horizon"] == 0)
        test_cycles = check_settle(test_settle)
        assert sum(c["entries"] > 0 for c in test_cycles) == activated
        result["confirmation"] = {"initial_states_and_prefixes_verified": len(test_base),
                                  "settle_active_scenes": activated, "settle_cycles": test_cycles}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "settle_cycles"}))


if __name__ == "__main__":
    main()
