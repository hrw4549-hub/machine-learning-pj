"""Render only measured CSV values; no interpolated/fabricated experiments."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--output", default="runs/figures")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    metrics = [("train_l1", "Training reconstruction L1"),
               ("val_prior_l1", "Validation chunk L1 (z=0)"),
               ("val_first_action_l1", "Validation first-action L1 (z=0)")]
    for run in args.runs:
        path = Path(run)
        with (path / "metrics.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        for ax, (metric, title) in zip(axes, metrics):
            points = [row for row in rows if row[metric] != ""]
            ax.plot([int(p["step"]) for p in points], [float(p[metric]) for p in points],
                    marker="o", markersize=3, label=path.name)
            ax.set(xlabel="Training iterations", ylabel="Normalized L1", title=title)
            ax.grid(alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.savefig(output / "training_curves.png", dpi=180)
    fig.savefig(output / "training_curves.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
