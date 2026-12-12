"""Plot contact probe coverage, including the paired action traces."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize_probe import load_results, read


def distributions(summary, output):
    cases = sorted([x for x in summary["case_results"] if x["best"] is not None],
                   key=lambda x: (x["reference"], x["seed"], x["step"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    ax = axes[0]
    x = range(1, len(cases) + 1)
    for key, color, label, marker in (("reference", "#566782", "ACT continuation", "o"),
                                      ("top", "#a65c2f", "Top geometry candidate", "^"),
                                      ("best", "#197f8a", "Best of executed trials", "s")):
        ax.scatter(x, [100 * case[key] for case in cases], s=26, alpha=.80, color=color,
                   marker=marker, label=label)
    ax.axhline(95, color="#aab0b5", ls="--", lw=1)
    ax.set(xlabel="Probe states, sorted by ACT result", ylabel="Minimum coverage in final 10 steps (%)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax = axes[1]
    for key, color, label in (("top_gain", "#a65c2f", "Top geometry candidate"),
                              ("best_gain", "#197f8a", "Best of executed trials")):
        values = sorted(100 * case[key] for case in cases)
        ax.step(values, np.arange(1, len(values) + 1) * 100 / len(values),
                where="post", label=label, color=color, linewidth=1.8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.axvline(0, color="#aab0b5", ls="--", lw=1)
    ax.set(xlabel="Change vs ACT continuation (percentage points)", ylabel="Probe states at or below change (%)")
    fig.suptitle("Panda Push-T contact-point trials", fontsize=14)
    fig.savefig(output / "contact_probe.png", dpi=175)
    plt.close(fig)


def traces(rows, summary, output):
    cases = [case for case in summary["case_results"] if case["best"] is not None]
    chosen = [
        ("Largest measured gain", max(cases, key=lambda case: case["best_gain"])),
        ("Typical response", sorted(cases, key=lambda case: case["best_gain"])[len(cases) // 2]),
        ("Largest top-ranked regression", min(cases, key=lambda case: case["top_gain"])),
    ]
    fig, axes = plt.subplots(1, len(chosen), figsize=(12.4, 3.9), layout="constrained")
    for ax, (label, meta) in zip(axes, chosen):
        case = next(c for c in rows[meta["seed"]]["cases"] if c["step"] == meta["step"])
        top = case["pushes"][0]
        best = max(case["pushes"], key=lambda branch: branch["end_min10"])
        for history, title, color, style in (
            (case["reference_trace"], "ACT continuation", "#566782", "-"),
            (top["trace"], "Top geometry candidate", "#a65c2f", "--"),
            (best["trace"], "Best executed trial", "#197f8a", "-"),
        ):
            ax.plot(range(len(history) + 1),
                    [100 * case["initial_coverage"], *[100 * t["coverage"] for t in history]],
                    color=color, label=title, ls=style, lw=1.7)
        ax.axhline(95, ls="--", lw=1, color="#aab0b5")
        ax.axvspan(23, 32, alpha=.08, color="#197f8a")
        ax.set(xlabel="Branch step", title=f"{label}\n{meta['seed']} at step {meta['step']}")
    axes[0].set_ylabel("Goal coverage (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    fig.savefig(output / "contact_cases.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = read(args.output / "probe_summary.json")
    distributions(summary, args.output)
    traces(load_results(args.source), summary, args.output)


if __name__ == "__main__":
    main()

