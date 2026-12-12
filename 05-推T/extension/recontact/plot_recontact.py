"""Plot terminal success and representative paired recontact trajectories."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize_recontact import read

LABELS = {"received": "Received ACT++", "current": "Current controller", "recontact": "Add active recontact"}
COLORS = {"received": "#6b7990", "current": "#006b61", "recontact": "#9b4727"}


def plot_metrics(summary, output):
    profiles = summary["profiles"]
    n = summary["verified_paired_initial_states"]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    x = np.arange(2)
    width = .68 / len(profiles)
    for index, (method, stats) in enumerate(profiles.items()):
        counts = [stats["final90"], stats["final95"]]
        bars = ax.bar(x + width * (index - (len(profiles) - 1) / 2),
                      [100 * count / n for count in counts], width,
                      color=COLORS[method], label=LABELS[method])
        ax.bar_label(bars, labels=[f"{count}/{n}" for count in counts], padding=4)
    ax.set(xticks=x, xticklabels=("≥90% coverage", "≥95% coverage"),
           ylim=(0, 105), ylabel="Terminal success rate (%)")
    ax.set_title(f"Panda Push-T · {n} paired {summary['split']} scenes", loc="left", weight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_cases(root, summary, output):
    cases = summary["cases"]
    if not cases:
        return
    order = sorted(cases, key=lambda case: case["recontact_min10"] - case["current_min10"])
    recovered = [case for case in order
                 if any(case["current_min10"] < threshold <= case["recontact_min10"] for threshold in (.90, .95))]
    examples = [(recovered or order)[-1]]
    worst = next((case for case in order if case != examples[0]), None)
    if worst is not None:
        examples.append(worst)
    paths = {path.name.split(".")[0]: path
             for path in (root / summary["split"]).glob("shard*/*.json.gz")}
    fig, axes = plt.subplots(len(examples), 1, figsize=(8.2, 2.7 * len(examples)),
                            squeeze=False, sharex=True, layout="constrained")
    for ax, case in zip(axes[:, 0], examples):
        seed = case["seed"]
        for method in ("current", "recontact"):
            trail = read(paths[f"{seed}_{method}"])["trace"]
            ax.plot([row["step"] for row in trail], [100 * row["coverage"] for row in trail],
                    linewidth=1.6, color=COLORS[method], label=LABELS[method])
        ax.axvspan(case["step"], case["step"] + case["intervention_steps"] - 1,
                   alpha=.19, color=COLORS["recontact"], label="Recontact")
        ax.axvspan(291, 300, alpha=.12, color=COLORS["received"])
        for threshold in (90, 95):
            ax.axhline(threshold, color="#747474", linestyle="--", linewidth=.65)
        ax.set(ylim=(0, 102), xlim=(1, 300), ylabel="Coverage (%)")
        ax.set_title(f"Scene {seed} · {case['contact_samples_added']} new contact samples", loc="left", fontsize=11)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].legend(frameon=False, loc="upper left")
    axes[-1, 0].set_xlabel("Simulation step")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "confirmation"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = read(args.root / f"{args.split}_summary.json")
    plot_metrics(summary, args.output / f"{args.split}_success.png")
    plot_cases(args.root, summary, args.output / f"{args.split}_cases.png")


if __name__ == "__main__":
    main()
