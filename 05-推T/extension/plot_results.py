"""Plot final hold rates and coverage traces without rerunning simulation."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {"fixed4": "Fixed 4", "fixed1": "Fixed 1", "adaptive": "Adaptive 4/1",
          "fixed4_cap": "Fixed 4 + cap", "fixed1_cap": "Fixed 1 + cap",
          "adaptive_cap": "Adaptive + cap", "fixed4_settle": "Fixed 4 + settle"}


def plot_summary(summary, output):
    methods = summary["methods"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9.5, max(3.3, 1.5 + 0.60 * len(methods))), layout="constrained")
    for name, metric, offset, color in [("90% terminal", "final90", -.16, "#99B0C7"),
                                        ("95% terminal", "final95", .16, "#126C69")]:
        values = [100 * row[metric] / row["n"] for row in methods.values()]
        labels = [f'{row[metric]}/{row["n"]}' for row in methods.values()]
        bars = ax.barh([i + offset for i in range(len(values))], values, height=.29,
                       label=name, color=color, zorder=3)
        ax.bar_label(bars, labels=labels, padding=4)
    phase = {"dev": "Development comparison", "test": "New initial-state confirmation",
             "reproduction": "Archived-scene reproduction"}[summary["split"]]
    ax.set_title(f"Panda Push-T  |  {phase}", loc="left", fontweight="bold", pad=16)
    ax.set_xlim(0, 106)
    ax.set_xticks(range(0, 101, 20), [f"{x}%" for x in range(0, 101, 20)])
    ax.set_yticks(range(len(methods)), [LABELS.get(x, x) for x in methods])
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.22, zorder=0)
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlabel("Last 10 of 300 steps at or above the coverage threshold")
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


def plot_episode(traces, output):
    fig, ax = plt.subplots(figsize=(9.5, 3.9), layout="constrained")
    seed = traces[0]["seed"]
    assert all(row["seed"] == seed for row in traces)
    for row in traces:
        trace = row["trace"]
        ax.plot([r["step"] / 10 for r in trace], [r["coverage"] * 100 for r in trace],
                label=LABELS.get(row["condition"], row["condition"]), lw=1.7)
    ax.axhline(95, color="#555555", linestyle="--", lw=1)
    ax.axhline(90, color="#888888", linestyle=":", lw=1)
    ax.set(xlim=(0, 30), ylim=(0, 101), ylabel="Goal coverage (%)", xlabel="Time (s)")
    ax.set_title(f"Panda Push-T  |  Scene {seed}", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--traces", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.summary is None) == (args.traces is None):
        parser.error("Select a summary or one or more per-episode traces")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.summary:
        plot_summary(json.loads(args.summary.read_text(encoding="utf-8")), args.output)
    else:
        rows = []
        for trace in args.traces:
            with gzip.open(trace, "rt", encoding="utf-8") as stream:
                rows.append(json.load(stream))
        plot_episode(rows, args.output)


if __name__ == "__main__":
    main()
