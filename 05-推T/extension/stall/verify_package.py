"""Check that the paired baseline matches the original package evaluator on sampled scenes."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from summarize_stall import digest, read, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--package-script", type=Path, required=True)
    parser.add_argument("--package-trace", type=Path, required=True)
    parser.add_argument("--package-summary", type=Path, required=True)
    args = parser.parse_args()
    baseline = {int(p.name.split("_")[0]): p
                for p in (args.root / "confirmation").glob("shard*/*_received.json.gz")}
    settings = read(args.package_summary)
    assert settings["policy_type"] == "act_plus" and not settings["temporal_ensemble"]
    assert (settings["exec_steps"], settings["proj_mode"], settings["servo_mode"]) == (4, "aligned", "calibrated")
    fields = ("step", "action_board", "target_xy", "tip_xyz", "block_xyz", "block_yaw",
              "coverage", "contact_samples")
    cases = []
    with gzip.open(args.package_trace, "rt", encoding="utf-8") as stream:
        for original in map(json.loads, stream):
            seed = original["seed"]
            local = read(baseline[seed])
            for key, value in local["initial_state"].items():
                assert original["initial_state"][key] == value, (seed, key)
            assert len(original["trace"]) == len(local["trace"]) == 300
            for expected, actual in zip(original["trace"], local["trace"]):
                for key in fields:
                    assert expected[key] == actual[key], (seed, actual["step"], key)
            for key in ("hold90", "hold95"):
                assert original[key]["success"] == local[key]["success"]
                assert original[key]["final_hold_success"] == local[key]["final"]
                assert original[key]["completion_steps"] == local[key]["first_hold_step"]
            cases.append({"seed": seed, "steps_equal": 300, "terminal90": local["hold90"]["final"],
                          "terminal95": local["hold95"]["final"]})
    assert cases and len(cases) == len({case["seed"] for case in cases})
    result = {"package_script_sha256": digest(args.package_script),
              "package_trace_sha256": digest(args.package_trace),
              "matched_trace_fields": fields, "cases": cases}
    write_json(args.root / "package_equivalence.json", result)
    print(f"Original evaluator matched all {sum(case['steps_equal'] for case in cases)} steps.")


if __name__ == "__main__":
    main()
