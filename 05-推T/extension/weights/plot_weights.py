"""Plot training, paired success rates, and selected Panda failure traces."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import read_json

LABELS = {"baseline": "50k baseline", "uniform-300": "Uniform +300", "targeted-300": "Targeted +300",
          "uniform-900": "Uniform +900", "targeted-900": "Targeted +900"}
COLORS = {"baseline": "#596781", "uniform": "#197f8a", "targeted": "#bd6029"}


def training_plot(root, output):
    fig, ax = plt.subplots(figsize=(8.4, 3.8), layout="constrained")
    for arm in ("uniform", "targeted"):
        with (root / f"{arm}.csv").open(newline="", encoding="utf-8") as stream:
            values = [float(row["action_l1"]) for row in csv.DictReader(stream)]
        window = 50
        smoothed = np.convolve(values, np.full(window, 1 / window), mode="valid")
        ax.plot(range(window, len(values) + 1), smoothed, color=COLORS[arm], label=arm.capitalize())
    for step in (300, 900):
        ax.axvline(step, color="#aab0b6", linewidth=1, linestyle="--")
    ax.set(xlabel="Additional optimizer updates", ylabel="Masked action L1 (normalized)",
           title="ACT++ decoder fine-tuning", xlim=(0, 925))
    ax.legend(title="Human-window sampling", frameon=False)
    ax.grid(axis="y", alpha=.23)
    fig.savefig(output / "training_curve.png", dpi=170)
    plt.close(fig)


def success_plot(stages, output):
    fig, axs = plt.subplots(1, len(stages), figsize=(8.4 + 4 * (len(stages) - 1), 4.1),
                            squeeze=False, layout="constrained")
    for (stage, summary), ax in zip(stages.items(), axs[0]):
        methods = summary["profiles"]
        x = np.arange(len(methods))
        for i, (metric, title, color) in enumerate((("final95", "95% coverage", "#197f8a"),
                                                      ("final90", "90% coverage", "#a6bfce"))):
            counts = [d[metric] for d in methods.values()]
            n = next(iter(methods.values()))["n"]
            bars = ax.bar(x + .34 * (i - .5), [100 * v / n for v in counts], width=.32,
                          color=color, label=title)
            ax.bar_label(bars, labels=[f"{v}/{n}" for v in counts], fontsize=9, padding=3)
        ax.set_xticks(x, [LABELS[key] for key in methods], rotation=13)
        ax.set(ylim=(0, 108), ylabel="Scenes with terminal hold (%)",
               title=f"Panda {stage} set · final 10 steps")
        ax.legend(loc="upper left", frameon=False, ncol=2)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(output / "panda_success.png", dpi=170)
    plt.close(fig)


def cases_plot(root, output, stage, summary):
    profiles = summary["profiles"]
    name = (summary.get("decision", {}).get("selected")
            or max((key for key in profiles if key != "baseline"),
                   key=lambda key: (profiles[key]["final95"], profiles[key]["final90"],
                                    profiles[key]["mean_last10_min"])))
    paths = {p.name: p for p in (root / stage).glob("shard*/*.json.gz")}
    paired = summary["contrasts"]["baseline_to_" + name]["final95"]

    def read_pair(seed):
        return [read_json(paths[f"{seed}_{key}.json.gz"]) for key in ("baseline", name)]

    examples = []
    for label, category in (("Improvement", "improved_seeds"), ("Regression", "regressed_seeds")):
        if paired[category]:
            examples.append((label, read_pair(min(paired[category]))))
    for path in sorted(paths.values()):
        if not path.name.endswith("_baseline.json.gz"):
            continue
        baseline = read_json(path)
        candidate = read_json(paths[f"{baseline['seed']}_{name}.json.gz"])
        if .90 <= baseline["peak_coverage"] < .95 and .90 <= candidate["peak_coverage"] < .95:
            examples.append(("Both peaked below 95%", [baseline, candidate]))
            break
    if not examples:
        return
    fig, axs = plt.subplots(1, len(examples), figsize=(4 * len(examples), 3.4),
                            squeeze=False, layout="constrained")
    for (label, rows), ax in zip(examples, axs[0]):
        for row in rows:
            key = row["weight"]
            ax.plot([s["step"] for s in row["trace"]], [100 * s["coverage"] for s in row["trace"]], color=COLORS[key.split("-")[0]],
                    label=LABELS[key], linewidth=1.7)
        ax.axhline(95, color="#404549", linestyle="--", linewidth=.8)
        ax.axhline(90, color="#9eaaaf", linestyle=":", linewidth=.8)
        ax.set(title=f"{label} · {rows[0]['seed']}", xlabel="Control step", ylabel="Coverage (%)", ylim=(0, 103))
        ax.legend(loc="lower right", frameon=False)
    fig.savefig(output / "paired_cases.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stages = {"development": read_json(args.root / "development_summary.json")}
    confirmation = args.root / "confirmation_summary.json"
    if confirmation.exists():
        stages["confirmation"] = read_json(confirmation)
    training_plot(args.root, args.output)
    success_plot(stages, args.output)
    stage = next(reversed(stages))
    cases_plot(args.root, args.output, stage, stages[stage])


if __name__ == "__main__":
    main()

