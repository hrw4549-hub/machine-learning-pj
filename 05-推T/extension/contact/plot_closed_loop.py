"""Plot paired terminal holds and recovery examples for a closed-loop split."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from probe_contacts import BRANCH_STEPS, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "confirmation"), required=True)
    args = parser.parse_args()
    report = read(args.root / f"{args.split}_summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), layout="constrained")
    ax = axes[0]
    for offset, method, color, caption in ((-.18, "baseline", "#566782", "ACT++ 50k"),
                                             (.18, "geometry", "#197f8a", "ACT++ + contact recovery")):
        row = report["profiles"][method]
        rates = [100 * row[m] / row["n"] for m in ("final95", "final90")]
        bars = ax.bar(np.arange(2) + offset, rates, width=.34, color=color, label=caption)
        ax.bar_label(bars, labels=[f'{row[m]}/{row["n"]}' for m in ("final95", "final90")],
                     fontsize=10, padding=3)
    ax.set_xticks(range(2), ["95% threshold", "90% threshold"])
    ax.set(ylim=(0, 110), ylabel="Final 10 steps held (%)", title="Paired terminal success")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax = axes[1]
    recoveries = report["recovery"]["cases"]
    if recoveries:
        gains = sorted(100 * (r["recovery_end_min10"] - r["baseline_same_window_min10"]) for r in recoveries)
        ax.barh(range(1, len(gains) + 1), gains, color=["#a65c2f" if gain < 0 else "#197f8a" for gain in gains])
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.axvline(0, color="#727a80", linewidth=1)
    ax.set(title=f'At the end of each recovery ({len(recoveries)} triggers)',
           xlabel="Change in 10-step minimum coverage (percentage points)", ylabel="Triggered scene (rank)")
    fig.suptitle(f"Panda Push-T {args.split} set", fontsize=14)
    fig.savefig(args.output / f"{args.split}_success.png", dpi=175)
    plt.close(fig)

    if not recoveries:
        return
    best = max(recoveries, key=lambda r: (int(r["final95"]) - int(r["baseline_final95"]),
                                         r["recovery_end_min10"] - r["baseline_same_window_min10"]))
    worst = min(recoveries, key=lambda r: (int(r["final95"]) - int(r["baseline_final95"]),
                                          r["recovery_end_min10"] - r["baseline_same_window_min10"]))
    examples = [best] if best == worst else [best, worst]
    fig, axes = plt.subplots(1, len(examples), figsize=(5.6 * len(examples), 4.0),
                            squeeze=False, layout="constrained")
    for ax, r in zip(axes[0], examples):
        for method, label, color in (("baseline", "ACT++ 50k", "#566782"),
                                     ("geometry", "ACT++ + recovery", "#197f8a")):
            path = next((args.root / args.split).glob(f"shard*/{r['seed']}_{method}.json.gz"))
            row = read(path)
            ax.plot([s["step"] for s in row["trace"]], [100 * s["coverage"] for s in row["trace"]],
                    color=color, label=label, linewidth=1.6)
        ax.axhline(95, ls="--", lw=1, color="#aab0b5")
        ax.axvspan(r["step"], r["step"] + BRANCH_STEPS - 1, alpha=.12, color="#197f8a")
        ax.set(title=f"Panda scene {r['seed']}", xlabel="Control step", ylabel="Coverage (%)", ylim=(0, 104))
        ax.legend(frameon=False, loc="lower right")
    fig.savefig(args.output / f"{args.split}_cases.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()

