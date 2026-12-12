"""Plot paired terminal results and the most changed guarded scenes."""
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
    parser.add_argument("--split", choices=("development", "confirmation"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = read_json(args.root / f"{args.split}_summary.json")
    methods = (("geometry", "#596a82", "Geometry"), ("guard", "#207d84", "Geometry + guard"))
    fig, ax = plt.subplots(figsize=(6.8, 3.7), layout="constrained")
    for offset, (method, color, name) in zip((-.18, .18), methods):
        stats = report["profiles"][method]
        counts = [stats["final95"], stats["final90"]]
        bars = ax.bar(np.arange(2) + offset, [100 * n / stats["n"] for n in counts],
                      width=.34, color=color, label=name)
        ax.bar_label(bars, labels=[f'{n}/{stats["n"]}' for n in counts], padding=4)
    ax.set_xticks(range(2), ["95% coverage", "90% coverage"])
    ax.set(title=f"Panda Push-T · {args.split} set", ylabel="Success over final 10 steps (%)", ylim=(0, 110))
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(args.output / f"{args.split}_success.png", dpi=175)
    plt.close(fig)
    affected = report["affected_cases"]
    if not affected:
        return

    def gain(case):
        return case["guard_min10"] - case["geometry_min10"]

    chosen = [max(affected, key=gain), min(affected, key=gain)]
    if chosen[0] == chosen[1]:
        chosen.pop()
    fig, axes = plt.subplots(1, len(chosen), figsize=(5.2 * len(chosen), 3.5), squeeze=False, layout="constrained")
    for ax, case in zip(axes[0], chosen):
        seed = case["seed"]
        for method, color, label in methods:
            p = next((args.root / args.split).glob(f"shard*/{seed}_{method}.json.gz"))
            trace = read_json(p)["trace"]
            ax.plot([r["step"] for r in trace], [100 * r["coverage"] for r in trace],
                    color=color, linewidth=1.8, label=label)
        first = case["first_blocked"]["step"]
        ax.axvline(first, color="#989fa7", ls=":", lw=1, label="First skipped push")
        ax.axhline(95, color="#989fa7", ls="--", lw=1)
        ax.set(title=f"Scene {seed}", xlabel="Control step", ylabel="Goal coverage (%)", ylim=(0, 103))
        ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(args.output / f"{args.split}_cases.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()

