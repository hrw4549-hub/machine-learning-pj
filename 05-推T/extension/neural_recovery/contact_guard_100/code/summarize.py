"""Verify shard membership and recompute aggregate Push-T evaluation results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate import GROUPS, REPLICATION_SPLITS, fixed_scenes, summarize
from prepare_data import load


def aggregate(args):
    summary = {}
    configuration = set()
    for group in getattr(args, "groups", GROUPS):
        paths = sorted(args.results.glob(f"{group}-*.json.gz"))
        if not paths:
            paths = [args.results / f"{group}.json.gz"]
        episodes = []
        for path in paths:
            payload = load(path)
            assert payload["group"] == group and payload["split"] == args.split
            configuration.add((payload["checkpoint_sha256"], payload["execute"], payload["candidates"],
                               payload.get("refine", False), payload.get("stop_sha256"), payload.get("second_sha256"),
                               json.dumps(payload.get("recovery"), sort_keys=True)))
            episodes.extend(payload["episodes"])
            for row in payload["episodes"]:
                trace = payload["traces"][str(row["seed"])]
                covers = [r["coverage"] for r in trace]
                assert [r["step"] for r in trace] == list(range(row["boundary"] + 1, 301))
                assert abs(covers[-1] - row["last_coverage"]) < 1e-12
                for threshold in (90, 95):
                    cutoff = threshold / 100
                    assert row[f"final{threshold}"] == (min(covers[-10:]) >= cutoff)
                    calculated = any(min(covers[i:i + 10]) >= cutoff for i in range(len(covers) - 9))
                    assert row[f"process{threshold}"] == calculated
        seeds = [row["seed"] for row in episodes]
        assert len(seeds) == len(set(seeds)), f"Duplicate {group} scenario"
        expected = [seed for seed, _ in fixed_scenes(args, group)]
        if args.limit:
            expected = expected[:args.limit]
        assert set(seeds) == set(expected), f"Incomplete or unrecognized {group} scenario"
        summary[group] = summarize(episodes)
    assert len(configuration) == 1, "Shards used different models or parameters."
    checkpoint, execute, candidates, refine, stop_checkpoint, second_checkpoint, recovery = configuration.pop()
    result = {"split": args.split, "checkpoint_sha256": checkpoint, "execute": execute, "candidates": candidates,
              "refine": refine, "stop_sha256": stop_checkpoint, "second_sha256": second_checkpoint, "groups": summary}
    if recovery != "null":
        result["recovery"] = json.loads(recovery)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test", *REPLICATION_SPLITS), required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.dumps(aggregate(args), indent=2)
    args.output.write_text(data, encoding="utf8")
    print(data)
