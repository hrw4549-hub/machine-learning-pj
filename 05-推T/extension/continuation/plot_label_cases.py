"""Show reclassified examples with archived movement and ACT continuation."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import read_json


def draw(ax, row, measured, extended, title):
    seed, step, index = row["seed"], row["step"], row["branch"]
    path = Path(f"shard{(seed - 756000) % 8}") / f"{seed}.json.gz"
    before = next(r for r in read_json(measured / path)["cases"] if r["step"] == step)
    after = next(r for r in read_json(extended / path)["cases"] if r["step"] == step)
    initial = before["initial_coverage"]
    histories = [
        ("ACT throughout", "#596a82", before["reference_trace"] + after["reference_continuation"]),
        ("Short push, then ACT", "#217e84", before["pushes"][index]["trace"] + after["branches"][index]["continuation"]),
    ]
    for label, color, trace in histories:
        ax.plot(range(65), [100 * initial, *[100 * t["coverage"] for t in trace]],
                color=color, linewidth=1.8, label=label)
    ax.axhline(95, color="#989fa7", ls="--", linewidth=1)
    ax.axvline(32, color="#989fa7", ls=":", linewidth=1)
    for start, end in ((23, 32), (55, 64)):
        ax.axvspan(start, end, alpha=.10, color="#217e84")
    ax.set(title=f"{title}\nScene {seed}, step {step}, candidate {index + 1}",
           xlabel="Steps since branch point", ylabel="Goal coverage (%)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--short-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_json(args.root / "labels.json")
    examples = []
    gained = [r for r in rows if r["long"] and not r["short"]]
    lost = [r for r in rows if r["short"] and not r["long"]]
    if gained:
        examples.append(("Delayed improvement", max(gained, key=lambda r: r["long_min10"] - r["short_min10"])))
    if lost:
        examples.append(("No longer qualifies", min(lost, key=lambda r: r["long_min10"])))
    if not examples:
        raise ValueError("The dataset has no reclassified examples")
    fig, axes = plt.subplots(1, len(examples), figsize=(5.6 * len(examples), 3.6),
                             squeeze=False, layout="constrained")
    for ax, (title, row) in zip(axes[0], examples):
        draw(ax, row, args.short_probe, args.root / "probe", title)
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "label_cases.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()

