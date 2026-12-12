"""Plot the effects of screening the Panda contact ranking labels."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import read_json

METHODS = ("geometry", "raw", "clean")
COLORS = ("#596a82", "#ad622e", "#18808c")
NAMES = ("Geometry", "Peak-95 labels", "Screened labels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "confirmation"), default="development")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    local = read_json(args.root / "scene_loo.json")["scores"]
    closed = read_json(args.root / f"{args.split}_summary.json")["profiles"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.05), layout="constrained")
    panels = ((local, ("strict", "below90"), ("Strictly usable", "Below 90%"),
               "Leave-one-scene-out branches", 60),
              (closed, ("final95", "final90"), ("95% threshold", "90% threshold"),
               f"Panda closed-loop {args.split}", 108))
    for ax, (table, metrics, ticks, title, ceiling) in zip(axes, panels):
        for offset, key, label, color in zip((-.26, 0., .26), METHODS, NAMES, COLORS):
            row = table[key]
            counts = [row[m] for m in metrics]
            bars = ax.bar(np.arange(2) + offset, [100 * v / row["n"] for v in counts],
                          .24, label=label, color=color)
            ax.bar_label(bars, labels=[f'{v}/{row["n"]}' for v in counts], padding=3, fontsize=9)
        ax.set_xticks(range(2), ticks)
        ax.set(ylim=(0, ceiling), ylabel="Cases (%)", title=title)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(args.output / f"{args.split}_comparison.png", dpi=175)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 3.5), layout="constrained")
    for key, color, label in zip(METHODS[1:], COLORS[1:], NAMES[1:]):
        losses = read_json(args.root / f"{key}_loss.json")
        ax.plot([r["update"] for r in losses], [r["bce"] for r in losses], color=color, label=label, lw=1.9)
    ax.set(xlabel="Optimizer update", ylabel="Weighted binary cross-entropy",
           title="CUDA training loss on each arm's own labels")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(args.output / "training_curve.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()

