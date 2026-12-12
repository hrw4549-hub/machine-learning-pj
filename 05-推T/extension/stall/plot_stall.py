"""Plot the matched confirmation result and representative scene trajectories."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize_stall import read

LABELS = {"received": "Received ACT++", "guard": "Geometry + guard", "continuation": "Guard + stall continuation"}
COLORS = {"received": "#63738d", "guard": "#006b61", "continuation": "#973e20"}


def success_chart(stats, output):
    profiles = stats["profiles"]
    n = profiles["received"]["n"]
    x = np.arange(2)
    width = .65 / len(profiles)
    fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    for index, (method, profile) in enumerate(profiles.items()):
        counts = [profile["final90"], profile["final95"]]
        offset = (index - (len(profiles) - 1) / 2) * width
        bars = ax.bar(x + offset, [count / n * 100 for count in counts], width,
                      label=LABELS[method], color=COLORS[method])
        ax.bar_label(bars, labels=[f"{count}/{n}" for count in counts], padding=4)
    ax.set(xticks=x, xticklabels=("≥90% coverage", "≥95% coverage"), ylim=(0, 104),
           ylabel="Terminal success rate (%)")
    ax.set_title(f"Panda Push-T · {n} paired initial states", loc="left", weight="bold")
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "confirmation_success.png", dpi=200)
    plt.close(fig)


def case_chart(root, stats, output):
    selected = stats["selected_on_development"]
    paired = stats["paired"][f"{selected}_vs_received"]
    examples = []
    choices = [(paired["final90"]["improved_seeds"], "90% gain vs. package", "received"),
               (paired["final95"]["improved_seeds"], "95% gain vs. package", "received"),
               (paired["final95"]["regressed_seeds"], "95% loss vs. package", "received")]
    if selected == "continuation":
        effect = stats["paired"]["continuation_vs_guard"]["final95"]
        choices.insert(0, (effect["improved_seeds"], "95% gain from continuation", "guard"))
    for seeds, label, baseline in choices:
        seed = next((s for s in seeds if s not in [case[0] for case in examples]), None)
        if seed is not None:
            examples.append((seed, label, baseline))
    if not examples:
        return
    paths = {p.stem.split(".")[0]: p for p in (root / "confirmation").glob("shard*/*.json.gz")}
    fig, axs = plt.subplots(len(examples), 1, sharex=True, squeeze=False,
                            figsize=(8.4, 2.05 * len(examples) + .5), layout="constrained")
    for ax, (seed, label, baseline) in zip(axs[:, 0], examples):
        for method in (baseline, selected):
            row = read(paths[f"{seed}_{method}"])
            trace = row["trace"]
            ax.plot([r["step"] for r in trace], [r["coverage"] * 100 for r in trace],
                    label=LABELS[method], color=COLORS[method], linewidth=1.5)
            for event in (row.get("recovery"), row.get("continuation")):
                if event:
                    ax.axvline(event["step"], color=COLORS[method], linestyle=":", alpha=.55)
        for y in (90, 95):
            ax.axhline(y, color="#777777", linewidth=.6, linestyle="--")
        ax.axvspan(291, 300, alpha=.12, color="#63738d")
        ax.set_title(f"Seed {seed} · {label}", loc="left", fontsize=10)
        ax.set(ylabel="Coverage (%)", ylim=(0, 102), xlim=(1, 300))
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(frameon=False, loc="lower right", fontsize=9)
    axs[-1, 0].set_xlabel("Simulation step")
    fig.savefig(output / "confirmation_cases.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stats = read(args.root / "confirmation_summary.json")
    success_chart(stats, args.output)
    case_chart(args.root, stats, args.output)


if __name__ == "__main__":
    main()
