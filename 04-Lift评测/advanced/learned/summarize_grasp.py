"""Aggregate fixed test-seed results for the tool-controlled and learned policies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from collect import REPLICATION, TEST


def aggregate(results, split="test", task=None):
    seed_sets = {"test": TEST, "replication": REPLICATION}[split]
    tasks = (task,) if task else tuple(seed_sets)
    report = {}
    for method in ("script", "learned"):
        report[method] = {}
        for task in tasks:
            expected = seed_sets[task]
            shards = [json.loads(path.read_text(encoding="utf8"))
                      for path in sorted(results.glob(f"{method}_{task}_*.json"))]
            assert shards and all(row["task"] == task and row["split"] == split for row in shards)
            configs = {(row["checkpoint_sha256"], row["execute"], row.get("wrist_control", "canonical"))
                       for row in shards}
            assert len(configs) == 1
            checkpoint, execute, wrist_control = configs.pop()
            assert (checkpoint is not None) == (method == "learned")
            episodes = sorted((r for row in shards for r in row["results"]), key=lambda r: r["seed"])
            assert [r["seed"] for r in episodes] == list(expected)
            num_objects = 6 if task == "six" else 3
            assert all(len(r["objects"]) == num_objects and r["success"] == all(o["success"] for o in r["objects"])
                       for r in episodes)
            report[method][task] = {"episodes": len(episodes), "successful_episodes": sum(r["success"] for r in episodes),
                                    "successful_objects": sum(o["success"] for r in episodes for o in r["objects"]),
                                    "lifted_objects": sum(o["first_hold_step"] is not None
                                                          for r in episodes for o in r["objects"]),
                                    "objects": len(episodes) * num_objects, "checkpoint_sha256": checkpoint,
                                    "execute": execute, "wrist_control": wrist_control, "results": episodes}
    for task in tasks:
        learned = report["learned"][task]["results"]
        scripted = report["script"][task]["results"]
        report["learned"][task]["paired_episode_changes"] = {
            "improved": sum(a["success"] and not b["success"] for a, b in zip(learned, scripted)),
            "regressed": sum(b["success"] and not a["success"] for a, b in zip(learned, scripted)),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "replication"), default="test")
    parser.add_argument("--task", choices=("six", "dual"))
    args = parser.parse_args()
    report = aggregate(args.results, args.split, args.task)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf8")
    for mode, tasks in report.items():
        for task, values in tasks.items():
            print(mode, task, {k: v for k, v in values.items() if k != "results"})
