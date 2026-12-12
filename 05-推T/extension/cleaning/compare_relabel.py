"""Check whether retaining transient successes as negatives helps offline ranking."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import torch

import train_rankers as trainer
from probe_contacts import read, write_json

SEEDS = (1947, 1948, 1949)
METHODS = ("raw", "clean", "relabel")


def dataset(rows, method):
    if method != "relabel":
        return rows, method
    return [{**row, "peak95": row["usable"]} for row in rows], "raw"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    rows = read(args.root / "labels.json")
    scenes = sorted({row["seed"] for row in rows})
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    runs = []
    for seed in SEEDS:
        trainer.SEED = seed
        stats = {}
        for method in METHODS:
            choices = []
            for held_out in scenes:
                training, arm = dataset([row for row in rows if row["seed"] != held_out], method)
                validation = [row for row in rows if row["seed"] == held_out]
                model, center, scale, _ = trainer.train(training, arm)
                scores = trainer.predict(model, center, scale, [row["features"] for row in validation])
                groups = defaultdict(list)
                for row, score in zip(validation, scores):
                    groups[row["step"]].append((row, score))
                choices.extend(max(group, key=lambda point: point[1])[0] for group in groups.values())
            stats[method] = {"n": len(choices), "strict": sum(row["usable"] for row in choices),
                             "final95": sum(row["end_min10"] >= .95 for row in choices),
                             "below90": sum(row["end_min10"] < .90 for row in choices)}
        runs.append({"seed": seed, "scores": stats})
        print(seed, stats, flush=True)
    write_json(args.root / "offline_sensitivity.json",
               {"runs": runs, "note": "Exploratory leave-one-scene-out results only; no model changed after development."})


if __name__ == "__main__":
    main()

