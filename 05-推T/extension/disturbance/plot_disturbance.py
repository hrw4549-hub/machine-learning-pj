"""Plot paired Push-T results and animate an archived reset trajectory."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from summarize_disturbance import AFTER_STEP, read
from contact_path import RIM, rotation

LABELS = {"received_clean": "Received · clean", "current_clean": "Our controller · clean",
          "received_reset": "Received · reset", "current_reset": "Our controller · reset"}
COLORS = {"received_clean": "#708198", "current_clean": "#167f72",
          "received_reset": "#a1afc2", "current_reset": "#b6502d"}


def success_chart(summary, dst):
    fig, ax = plt.subplots(figsize=(8.6, 4.5), layout="constrained")
    x = np.arange(2)
    n = summary["n"]
    for index, (method, label) in enumerate(LABELS.items()):
        row = summary["profiles"][method]
        counts = [row["final90"], row["final95"]]
        bars = ax.bar(x + .18 * (index - 1.5), np.array(counts) * 100 / n, .17,
                      color=COLORS[method], label=label)
        ax.bar_label(bars, labels=[f"{count}/{n}" for count in counts], padding=3, fontsize=9)
    ax.set(xticks=x, xticklabels=("≥90% coverage", "≥95% coverage"), ylim=(0, 108), ylabel="Terminal success (%)")
    ax.set_title(f"Panda Push-T · T repositioned after step {AFTER_STEP}", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=.21)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=9)
    fig.savefig(dst, dpi=180)
    plt.close(fig)


def case_chart(root, summary, dst):
    def impact(row):
        return row["current"]["coverage_before"] - row["reset_coverage"]

    scenes = sorted(summary["scenes"], key=impact, reverse=True)
    success = next((r for r in scenes if r["current"]["hold90"]["final"]), scenes[0])
    failure = next((r for r in scenes if not r["current"]["hold90"]["final"] and r != success), None)
    examples = [success, failure] if failure else [success]
    files = {path.name.split(".")[0]: path for path in root.glob("shard*/*.json.gz")}
    fig, axes = plt.subplots(len(examples), 1, sharex=True, squeeze=False,
                            figsize=(8.6, 3.0 * len(examples)), layout="constrained")
    for ax, case in zip(axes[:, 0], examples):
        seed = case["seed"]
        for method in ("current_clean", "received_reset", "current_reset"):
            row = read(files[f"{seed}_{method}"])
            steps = [t["step"] for t in row["trace"]]
            coverages = [t["coverage"] * 100 for t in row["trace"]]
            if "disturbance" in row:
                steps.insert(AFTER_STEP, AFTER_STEP)
                coverages.insert(AFTER_STEP, case["reset_coverage"] * 100)
            ax.plot(steps, coverages, label=LABELS[method], color=COLORS[method], linewidth=1.55)
        ax.axvline(AFTER_STEP, color="#60646a", linestyle=":", linewidth=1.)
        ax.axvspan(291, 300, color="#718096", alpha=.15)
        for threshold in (90, 95):
            ax.axhline(threshold, color="#7d828a", linestyle="--", linewidth=.65)
        ax.set(ylim=(0, 103), xlim=(1, 300), ylabel="Coverage (%)")
        ax.set_title(f"Scene {seed} · reset coverage {case['reset_coverage']:.1%}", loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    axes[-1, 0].set_xlabel("Simulation step")
    fig.savefig(dst / "reset_cases.png", dpi=180)
    plt.close(fig)
    return read(files[f"{success['seed']}_current_reset"])


def animate(row, output):
    event = row["disturbance"]
    # Draw measured planar poses using the same outline and world scale as the Panda environment.
    trace = row["trace"]
    pose = np.array(event["rotation_after"])
    reset = {"step": AFTER_STEP, "block_xyz": event["block_after"], "tip_xyz": event["tip_xyz"],
             "yaw": np.arctan2(pose[1, 0], pose[0, 0]), "coverage": event["coverage_after"]}
    indices = sorted(set(range(0, len(trace), 3)) | {AFTER_STEP - 1, len(trace) - 1})
    sequence = [(trace[i], False) for i in indices]
    sequence.insert(indices.index(AFTER_STEP - 1) + 1, (reset, True))

    def board(xy):
        return np.rint(np.asarray(xy) * [455, -455] + [160, 181]).astype(np.int32)

    outline = RIM * (.46 / 512)
    goal = board(outline @ rotation(-np.pi / 4).T)
    frames, delays = [], []
    for rec, marked in sequence:
        frame = np.full((320, 320, 3), 250, dtype=np.uint8)
        cv2.rectangle(frame, (55, 76), (265, 286), (221, 226, 232), 2)
        cv2.fillPoly(frame, [goal], (164, 220, 197))
        block = outline @ rotation(rec["yaw"]).T + np.asarray(rec["block_xyz"][:2])
        cv2.fillPoly(frame, [board(block)], (74, 85, 108))
        cv2.circle(frame, tuple(board(rec["tip_xyz"][:2])), 6, (192, 67, 37), -1, cv2.LINE_AA)
        state = "T repositioned" if marked else ("After reset" if rec["step"] > AFTER_STEP else "Before reset")
        cv2.putText(frame, f"Panda Push-T  |  {row['seed']}", (15, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    .56, (28, 37, 50), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Step {rec['step']:03}  {state}", (15, 48), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (150, 36, 15) if marked else (28, 37, 50), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Coverage {rec['coverage']:.1%}", (15, 307), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (28, 37, 50), 1, cv2.LINE_AA)
        frames.append(Image.fromarray(frame))
        delays.append(1200 if marked else 140)
    delays[-1] = 1000
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=delays, loop=0, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = read(args.root / "summary.json")
    success_chart(summary, args.output / "reset_success.png")
    representative = case_chart(args.root, summary, args.output)
    animate(representative, args.output / "reset_demo.gif")


if __name__ == "__main__":
    main()
