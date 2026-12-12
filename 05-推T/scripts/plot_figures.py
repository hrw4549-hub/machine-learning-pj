"""Generate publication-quality comparison, ablation, and diagnostic figures (ACT-Series Focused @ 25k)."""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval_common import classify_episode

BASELINE_EVIDENCE = (
    ROOT / "evidence" / "baseline"
    if (ROOT / "evidence" / "baseline").is_dir()
    else ROOT.parent / "PJ7_Task5" / "evidence"
)
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.alpha": 0.25,
    "savefig.dpi": 220,
})


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def categories_from_gz(gz_path: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            covs = [float(step["coverage"]) for step in r["trace"]]
            counts[classify_episode(covs, 0.90, 10)] += 1
    return {
        "held_at_end": int(counts["held_at_end"]),
        "held_then_lost": int(counts["held_then_lost"]),
        "reached_not_held": int(counts["reached_not_held"]),
        "never_reached": int(counts["never_reached"]),
    }


def _annotate_stacked(ax, x, stacks: list[tuple[str, list[int], str, str]]) -> None:
    bottom = np.zeros(len(x), dtype=float)
    for label, vals, color, txt_color in stacks:
        arr = np.asarray(vals, dtype=float)
        ax.bar(x, arr, bottom=bottom, width=0.52, label=label, color=color, edgecolor="white", linewidth=0.7)
        for xi, v, b in zip(x, arr, bottom):
            if v >= 3:
                ax.text(xi, b + v / 2.0, f"{int(v)}", ha="center", va="center",
                        fontsize=8.5, fontweight="bold", color=txt_color)
        bottom += arr


def plot_compare_2d() -> None:
    base_results = {r["name"]: r for r in load_json(BASELINE_EVIDENCE / "2d" / "final_results.json")}

    specs = []
    for key, label in (
        ("old166", "Baseline ACT\n(166 eps)"),
        ("new_seed11", "Baseline ACT\n(Seed 11, 25k)"),
        ("new_seed33", "Baseline ACT\n(Best S33, 25k)"),
    ):
        r = base_results[key]
        gz = BASELINE_EVIDENCE / "2d" / "episodes" / f"{key}.jsonl.gz"
        cats = categories_from_gz(gz)
        specs.append((label, r, cats))

    improved_2d_specs = [
        ("act_plus_seed11", "ACT++ v1\n(No Hold, 25k)", RESULTS_DIR / "2d" / "act_plus_seed11.jsonl.gz"),
        ("act_plus_v2_25k_seed11", "ACT++ v2\n(Hold@93.5%, S11)", RESULTS_DIR / "2d" / "act_plus_v2_25k_seed11" / "traces.jsonl.gz"),
        ("act_plus_v2_hold960_50k_seed33", "ACT++ v2 Final\n(Hold@96%, S33 50k)", RESULTS_DIR / "2d" / "act_plus_v2_hold960_50k_seed33" / "traces.jsonl.gz"),
    ]
    for folder, label, gz_path in improved_2d_specs:
        summary_p = RESULTS_DIR / "2d" / folder / "summary.json"
        if summary_p.exists():
            r = load_json(summary_p)
            cats = r.get("categories") or categories_from_gz(gz_path)
            specs.append((label, r, cats))

    if len(specs) <= 3:
        return

    labels = [s[0] for s in specs]
    h90 = [s[1]["hold90_successes"] / 50.0 * 100.0 for s in specs]
    fh90 = [s[1]["final_hold90_successes"] / 50.0 * 100.0 for s in specs]
    h95 = [s[1]["hold95_successes"] / 50.0 * 100.0 for s in specs]

    x = np.arange(len(labels))
    w = 0.25
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.8, 8.4), gridspec_kw={"height_ratios": [1.15, 0.9]})

    b1 = ax1.bar(x - w, h90, width=w, label="Process >=90% x10", color="#2b6cb0", edgecolor="white")
    b2 = ax1.bar(x, fh90, width=w, label="Final Hold >=90% x10", color="#38a169", edgecolor="white")
    b3 = ax1.bar(x + w, h95, width=w, label="Strict >=95% x10", color="#dd6b20", edgecolor="white")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 1.2, f"{val:.0f}%",
                     ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.0)
    ax1.set_ylabel("Success Rate (%) on 50 Scenes", fontsize=10.5)
    ax1.set_ylim(0, 110)
    ax1.set_title(
        "2D Push-T Performance (50 Scenes; Hold@96% 25k Mean: 60.7%/56.7% -> S33 50k: 72%/68%/42%)",
        fontsize=11.8, fontweight="bold", pad=10,
    )
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(frameon=True, loc="upper left", ncol=3, fontsize=9.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    _annotate_stacked(ax2, x, [
        ("Held at End (>=90%)", [s[2]["held_at_end"] for s in specs], "#38a169", "white"),
        ("Held Then Lost (Drift)", [s[2]["held_then_lost"] for s in specs], "#e53e3e", "white"),
        ("Reached >=90% (<10 Steps)", [s[2]["reached_not_held"] for s in specs], "#ecc94b", "#222222"),
        ("Never Reached 90%", [s[2]["never_reached"] for s in specs], "#cbd5e0", "#222222"),
    ])
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylabel("Episodes (out of 50)", fontsize=10.5)
    ax2.set_ylim(0, 56)
    ax2.set_title("Episode Outcome Breakdown (Drift Elimination via Stationary-Hold Supervision)",
                  fontsize=11.5, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle="--")
    ax2.legend(frameon=True, loc="upper right", ncol=4, fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "compare_2d_improved.png")
    plt.close(fig)


def plot_panda_ablation() -> None:
    base_panda = load_json(BASELINE_EVIDENCE / "robot" / "seed33_summary.json")
    base_cats = categories_from_gz(BASELINE_EVIDENCE / "robot" / "episodes" / "seed33.jsonl.gz")

    stages = [
        ("Baseline ACT\n(Orig Env, 25k)", base_panda, base_cats),
    ]
    candidates = [
        ("act_plus_full_sim2sim", "ACT++ v1\n(Full, No Hold)"),
        ("act_plus_v2_25k_full_sim2sim", "ACT++ v2\n(Hold@93.5%,\nFull S11)"),
        ("act_plus_v2_hold960_25k_orig_env", "ACT++ v2 Final\n(Orig Env, S11)"),
        ("act_plus_v2_hold960_25k_aligned_proj_only", "ACT++ v2 Final\n(Aligned Proj,\nS11)"),
        ("act_plus_v2_hold960_25k_full_sim2sim", "ACT++ v2 Final\n(Full Sim2Sim,\nS11 25k)"),
        ("act_plus_v2_hold960_50k_seed33_full_sim2sim", "ACT++ v2 Final\n(Full Sim2Sim,\nS33 50k)"),
    ]
    for fname, label in candidates:
        p = RESULTS_DIR / "panda" / f"{fname}.json"
        if p.exists():
            d = load_json(p)
            stages.append((label, d, d["categories"]))

    if len(stages) <= 1:
        return

    labels = [s[0] for s in stages]
    x = np.arange(len(stages))
    w = 0.25
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.4, 8.6), gridspec_kw={"height_ratios": [1.15, 0.9]})

    b1 = ax1.bar(x - w, [s[1]["hold90_successes"] / 20.0 * 100.0 for s in stages], width=w, label="Process >=90% x10", color="#2b6cb0")
    b2 = ax1.bar(x, [s[1]["final_hold90_successes"] / 20.0 * 100.0 for s in stages], width=w, label="Final Hold >=90% x10", color="#38a169")
    b3 = ax1.bar(x + w, [(s[1].get("hold95_successes") or 0) / 20.0 * 100.0 for s in stages], width=w, label="Strict >=95% x10", color="#dd6b20")

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 1.2, f"{val:.0f}%",
                     ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylabel("Percentage (%) across 20 Panda Scenes", fontsize=10.5)
    ax1.set_ylim(0, 110)
    ax1.set_title(
        "Panda MuJoCo 3D Ablation Ladder (20 Scenes; 25k Mean: 78.3%/78.3%/35.0% -> S33 50k: 85%/80%/55%)",
        fontsize=11.5, fontweight="bold", pad=10,
    )
    ax1.grid(axis="y", linestyle="--")
    ax1.legend(frameon=True, loc="upper left", ncol=3, fontsize=9.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    _annotate_stacked(ax2, x, [
        ("Held at End (>=90%)", [s[2]["held_at_end"] for s in stages], "#38a169", "white"),
        ("Held Then Lost (Drift)", [s[2]["held_then_lost"] for s in stages], "#e53e3e", "white"),
        ("Reached >=90% (<10 Steps)", [s[2]["reached_not_held"] for s in stages], "#ecc94b", "#222222"),
        ("Never Reached 90%", [s[2]["never_reached"] for s in stages], "#cbd5e0", "#222222"),
    ])
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.6)
    ax2.set_ylabel("Episodes (out of 20)", fontsize=10.5)
    ax2.set_ylim(0, 23.5)
    ax2.set_title("Panda Episode Outcome Breakdown (0/60 Drift across All 3 Hold@96% Final Seeds)",
                  fontsize=11.5, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle="--")
    ax2.legend(frameon=True, loc="upper right", ncol=4, fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "panda_ablation_ladder.png")
    plt.close(fig)


def plot_panda_per_episode() -> None:
    with gzip.open(BASELINE_EVIDENCE / "robot" / "episodes" / "seed33.jsonl.gz", "rt", encoding="utf-8") as f:
        base_eps = [json.loads(line) for line in f]

    series = [
        ("act_plus_full_sim2sim.jsonl.gz", "ACT++ v1 Full (No Hold)", "s--", "#63b3ed", 1.5),
        ("act_plus_v2_25k_full_sim2sim_traces.jsonl.gz", "ACT++ v2 Hold@93.5% (S11)", "o--", "#3182ce", 1.7),
        ("act_plus_v2_hold960_25k_seed33_full_sim2sim_traces.jsonl.gz", "ACT++ v2 Hold@96% (S33 25k)", "s-", "#2f855a", 1.9),
        ("act_plus_v2_hold960_50k_seed33_full_sim2sim_traces.jsonl.gz", "ACT++ v2 Final Hold@96% (S33 50k)", "^-", "#1a4e8a", 2.3),
    ]
    loaded = []
    for fname, label, fmt, color, lw in series:
        p = RESULTS_DIR / "panda" / fname
        if p.exists():
            with gzip.open(p, "rt", encoding="utf-8") as f:
                loaded.append((label, fmt, color, lw, [json.loads(line) for line in f]))

    if not loaded:
        return

    seeds = [e["seed"] for e in base_eps]
    x = np.arange(len(seeds))
    fig, ax = plt.subplots(figsize=(13.6, 6.2))
    ax.axhline(90.0, color="#e53e3e", linestyle="--", linewidth=1.2, label="90% Threshold")
    ax.axhline(95.0, color="#dd6b20", linestyle=":", linewidth=1.3, label="95% Strict Threshold")
    ax.plot(x, [e["final_coverage"] * 100.0 for e in base_eps], "o:", color="#718096",
            label="Baseline ACT (25k, Orig Env)", alpha=0.85, linewidth=1.5)

    for label, fmt, color, lw, eps in loaded:
        ax.plot(x, [e["final_coverage"] * 100.0 for e in eps], fmt, color=color, label=label, linewidth=lw)

    ax.set_xticks(x)
    ax.set_xticklabels([str(s)[-3:] for s in seeds], fontsize=9)
    ax.set_xlabel("Frozen Panda Test Scene Seed (753xxx)", fontsize=10.5)
    ax.set_ylabel("Final Step Coverage (%)", fontsize=10.5)
    ax.set_ylim(-5, 105)
    ax.set_title("Per-Scene Final Coverage on 20 Frozen Panda MuJoCo Test Scenes",
                 fontsize=12.5, fontweight="bold")
    ax.grid(True, linestyle="--")
    ax.legend(frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "panda_per_episode_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_sim2sim_diagnostics() -> None:
    p = RESULTS_DIR / "sim2sim_diagnostics.json"
    if not p.exists():
        return
    d = load_json(p)
    osc = d["osc_tracking"]
    names = list(osc.keys())
    errs = [osc[k]["mean_track_err_mm"] for k in names]
    ratios = [osc[k]["mean_step_response_ratio"] * 100 for k in names]
    labels = ["Original\n(20Hz, kp=280)", "Calibrated\n(50Hz, kp=900)", "Calibrated+Lead\n(50Hz, kp=1000)", "Aggressive\n(50Hz, kp=1200)"][:len(names)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    c = ["#a0aec0", "#63b3ed", "#2b6cb0", "#805ad5"][:len(names)]
    b1 = ax1.bar(range(len(names)), errs, color=c)
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{b.get_height():.2f}mm",
                 ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(range(len(names)))
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Mean Planar Tracking Error (mm)")
    ax1.set_title("Panda OSC Tracking Lag Reduction", fontweight="bold")
    ax1.set_ylim(0, max(errs) * 1.22)
    ax1.grid(axis="y", linestyle="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    b2 = ax2.bar(range(len(names)), ratios, color=c)
    ax2.axhline(100.0, color="#e53e3e", linestyle="--", linewidth=1.2, label="Ideal 100% Step")
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.1f}%",
                 ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Single-Step Displacement Response (%)")
    ax2.set_title("Policy-Step Command Execution Ratio", fontweight="bold")
    ax2.set_ylim(0, 130)
    ax2.grid(axis="y", linestyle="--")
    ax2.legend(loc="lower right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "sim2sim_diagnostics.png")
    plt.close(fig)


def plot_case_coverage() -> None:
    """Plot step-by-step coverage trajectories comparing 25k Baseline ACT vs ACT++ v1/v2 vs Diffusion Ref."""
    def load_map(path: Path) -> dict[int, list[dict]]:
        m = {}
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                m[int(r["seed"])] = r["trace"]
        return m

    base_panda_eps = load_map(BASELINE_EVIDENCE / "robot" / "episodes" / "seed33.jsonl.gz")
    base_2d_eps = load_map(BASELINE_EVIDENCE / "2d" / "episodes" / "new_seed33.jsonl.gz")

    panda_traces = []
    for fname, label, style, color, lw in (
        ("act_plus_full_sim2sim.jsonl.gz", "ACT++ v1 (No Hold)", "--", "#63b3ed", 1.5),
        ("act_plus_v2_25k_full_sim2sim_traces.jsonl.gz", "ACT++ v2 Hold@93.5% (S11)", "-.", "#2f855a", 1.9),
        ("act_plus_v2_hold960_50k_seed33_full_sim2sim_traces.jsonl.gz", "ACT++ v2 Final Hold@96% (S33 50k)", "-", "#1a4e8a", 2.3),
    ):
        p = RESULTS_DIR / "panda" / fname
        if p.exists():
            panda_traces.append((label, style, color, lw, load_map(p)))

    d2_traces = []
    for rel, label, style, color, lw in (
        ("act_plus_seed11.jsonl.gz", "ACT++ v1 (No Hold)", "--", "#63b3ed", 1.5),
        ("act_plus_v2_25k_seed11/traces.jsonl.gz", "ACT++ v2 Hold@93.5% (S11)", "-.", "#2f855a", 1.9),
        ("act_plus_v2_hold960_50k_seed33/traces.jsonl.gz", "ACT++ v2 Final Hold@96% (S33 50k)", "-", "#1a4e8a", 2.3),
    ):
        p = RESULTS_DIR / "2d" / rel
        if p.exists():
            d2_traces.append((label, style, color, lw, load_map(p)))

    if not (panda_traces and d2_traces):
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0), sharex=True, sharey=True)
    panels = [
        (axes[0, 0], "Panda Seed 753011 (Baseline Fail -> S33 50k: 97.9% Peak / 96.5%)", 753011, base_panda_eps, panda_traces),
        (axes[0, 1], "Panda Seed 753019 (Baseline Drift -> S33 50k: 98.7% Peak / 98.6%)", 753019, base_panda_eps, panda_traces),
        (axes[1, 0], "2D Seed 910006 (v1 & Hold@93.5% Fail -> S33 50k: 97.0%)", 910006, base_2d_eps, d2_traces),
        (axes[1, 1], "2D Seed 910005 (Hold@93.5% Fail -> S33 50k: 96.5%)", 910005, base_2d_eps, d2_traces),
    ]
    for ax, title, seed, base_map, traces in panels:
        tr_b = base_map[seed]
        steps = np.arange(1, len(tr_b) + 1)
        ax.axhline(90.0, color="#e53e3e", linestyle="--", linewidth=1.1, label="90% Threshold")
        ax.axhline(95.0, color="#dd6b20", linestyle=":", linewidth=1.2, label="95% Threshold")
        ax.plot(steps, [x["coverage"] * 100.0 for x in tr_b], color="#718096", linestyle=":",
                linewidth=1.5, label="Baseline ACT (25k, Seed 33)")
        for label, style, color, lw, m in traces:
            tr = m[seed]
            ax.plot(np.arange(1, len(tr) + 1), [x["coverage"] * 100.0 for x in tr],
                    color=color, linestyle=style, linewidth=lw, label=label)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(-2, 105)
        ax.grid(True, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 0].set_ylabel("Coverage (%)")
    axes[1, 0].set_ylabel("Coverage (%)")
    axes[1, 0].set_xlabel("Policy Step (10 Hz)")
    axes[1, 1].set_xlabel("Policy Step (10 Hz)")
    axes[0, 1].legend(loc="lower right", fontsize=8.0)
    fig.suptitle("Paired Step-by-Step Coverage Trajectories (Baseline vs ACT++ v1/v2 vs Delivered S33 50k)",
                 fontsize=12.0, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "case_coverage_improved.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_sim2sim_diagnostics()
    plot_compare_2d()
    plot_panda_ablation()
    plot_panda_per_episode()
    plot_case_coverage()
    print("Generated figures in", FIG_DIR)


if __name__ == "__main__":
    main()
