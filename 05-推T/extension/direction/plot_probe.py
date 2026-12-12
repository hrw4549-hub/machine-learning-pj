"""Plot the direction probe effects and selected replay trajectories."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiment import read, write_json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_effect(summary, output):
    points = summary["points"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True, layout="constrained")
    for i, ax in enumerate(axes, 1):
        changes = [100 * (p["score"][i] - p["score"][0]) for p in points]
        zones = [p["score"][i] >= .9 and changes[j] >= 2 - 1e-12 for j, p in enumerate(points)]
        colors = ["#17765D" if useful else "#68839E" for useful in zones]
        ax.scatter([100 * p["initial_coverage"] for p in points], changes, c=colors, alpha=.75,
                   s=24, linewidths=0)
        ax.axhline(0, linewidth=1, color="#48586A")
        ax.axhline(2, linewidth=1, linestyle="--", color="#17765D")
        ax.set_title(f'{"+" if i == 1 else "-"}10° rotation', loc="left", fontweight="bold")
        ax.set_xlabel("Coverage at decision point (%)")
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Change in minimum coverage over last 10 steps (pp)")
    fig.suptitle("Panda Push-T  |  Direction changes at the same decision points", fontsize=13,
                 fontweight="bold")
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


def plot_example(case, title, output):
    fig, ax = plt.subplots(figsize=(8.4, 3.9), layout="constrained")
    snap = case["snapshot"]
    for branch, name, color in zip(case["branches"], ("Original", "+10°", "−10°"),
                                   ("#344B67", "#B25937", "#157963")):
        values = [snap["initial_coverage"], *(r["coverage"] for r in branch["trace"])]
        ax.plot(range(len(values)), [100 * x for x in values], label=name, linewidth=1.8, color=color)
    ax.axvspan(14.5, 24, color="#6A87A4", alpha=.1)
    ax.axhline(90, linestyle=":", color="#555", linewidth=1)
    ax.axhline(95, linestyle="--", color="#555", linewidth=1)
    ax.set(xlabel="Steps from the branch point", ylabel="Goal coverage (%)", xlim=(0, 24))
    ax.set_title(title, loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="best")
    ax.grid(alpha=.17)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = read(args.summary)
    args.output.mkdir(parents=True, exist_ok=True)
    plot_effect(summary, args.output / "direction_effect.png")
    accepted = [p for p in summary["points"] if p["label"]]
    harm = min(summary["points"], key=lambda p: min(p["score"][1:]) - p["score"][0])
    examples = {"largest_loss": harm}
    if accepted:
        examples["largest_useful_gain"] = max(accepted, key=lambda p: p["score"][p["label"]] - p["score"][0])
    for kind, p in examples.items():
        scene = read(next(args.probe.glob(f'shard*/{p["seed"]}.json.gz')))
        case = scene["cases"][p["case_index"]]
        output = args.output / (kind + ".png")
        plot_example(case, f'Panda Push-T  |  Scene {p["seed"]}, step {p["step"]}', output)
    write_json(args.output / "examples.json", examples)


if __name__ == "__main__":
    main()
