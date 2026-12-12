"""Plot label changes and newly measured closed-loop success."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="development", choices=("development", "confirmation"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    labels = read_json(args.root / "labels.json")
    eval_result = read_json(args.root / f"{args.split}_summary.json")
    groups = ("geometry", "short", "long")
    names = ("Geometry", "32-step labels", "64-step labels")
    colors = ("#586980", "#b76132", "#217e84")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.25), layout="constrained")
    ax = axes[0]
    for pattern, marker, color, name in (
        ((False, False), ".", "#a0a9b2", "Neither passes"),
        ((True, True), "o", "#217e84", "Both pass"),
        ((True, False), "v", "#b76132", "Passes only at 32 steps"),
        ((False, True), "^", "#655a9a", "Passes only at 64 steps"),
    ):
        rows = [r for r in labels if (r["short"], r["long"]) == pattern]
        ax.scatter([100 * r["short_min10"] for r in rows], [100 * r["long_min10"] for r in rows],
                   marker=marker, s=27, color=color, alpha=.76, label=f"{name} ({len(rows)})")
    ax.axvline(95, color="#737d86", ls=":", linewidth=1)
    ax.axhline(95, color="#737d86", ls=":", linewidth=1)
    ax.set(xlabel="Minimum final-10 coverage at step 32 (%)",
           ylabel="Minimum final-10 coverage at step 64 (%)", title="Same-path relabeling")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax = axes[1]
    for offset, key, name, color in zip((-.25, 0, .25), groups, names, colors):
        r = eval_result["profiles"][key]
        counts = [r["final95"], r["final90"]]
        bars = ax.bar(np.arange(2) + offset, [100 * v / r["n"] for v in counts],
                      width=.23, label=name, color=color)
        ax.bar_label(bars, labels=[f'{v}/{r["n"]}' for v in counts], padding=3, fontsize=9)
    ax.set(title=f"Panda {args.split} scenes", ylabel="Final 10 steps held (%)", ylim=(0, 108))
    ax.set_xticks(range(2), ["95% threshold", "90% threshold"])
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(args.output / f"{args.split}_comparison.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()

