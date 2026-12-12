"""Plot real ACT optimization logs and validation checkpoints; never run a model.

Formal plots require all requested records to be complete. Missing or incomplete
inputs produce status.json and exit code 2, without fabricating curves.
Only training and development-validation files are read; no sealed test outcomes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ["baseline", "low_lr", "shift4", "chunk10", "kl1"]
SEEDS = [11, 22, 33, 44, 55]
MILESTONES = [200, 600, 2000, 6000, 10000]
METRICS = ["train_l1", "val_prior_l1", "val_first_action_l1"]
LABELS = {"baseline": "Baseline", "low_lr": "Low learning rate", "shift4": "Shift augmentation",
          "chunk10": "Chunk length 10", "kl1": "KL weight 1", "baseline_temporal": "Baseline + temporal ensemble"}
COLORS = {"baseline": "#545454", "low_lr": "#4477AA", "shift4": "#228833",
          "chunk10": "#CC8844", "kl1": "#AA66AA", "baseline_temporal": "#545454"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["status"]
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value for key, value in row.items()})


def load_training(root, relative, recipe, demos, seed):
    directory = root / relative
    config, summary, stats = [read_json(directory / name) for name in ("config.json", "summary.json", "stats.json")]
    if (not summary.get("status", "").startswith("training_complete")
            or summary.get("steps") != config["steps"] or config["steps"] != 10000):
        raise ValueError(f"Training has not completed the frozen 10000-step budget: {relative}")
    if int(config["seed"]) != seed or config["train_split"] != f"train_{demos}":
        raise ValueError(f"Incorrect seed or demonstration-count label: {relative}")
    if len(stats["train_demos"]) != demos or len(set(stats["train_demos"])) != demos:
        raise ValueError(f"Normalization statistics do not belong to {demos} distinct training demos: {relative}")
    normalization = {key: stats[key] for key in ("action_mean", "action_std", "state_mean", "state_std")}
    for key, values in normalization.items():
        if not values or not all(math.isfinite(float(v)) for v in values) or key.endswith("std") and not all(float(v) > 0 for v in values):
            raise ValueError(f"Invalid training-only normalization: {relative}/{key}")
    with (directory / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        raw = list(csv.DictReader(stream))
    rows = []
    for entry in raw:
        step = int(entry["step"])
        row = {"stage": "screen" if seed == 42 else "replicate", "recipe": recipe,
               "demos": demos, "seed": seed, "step": step, "training_run": relative}
        for metric in METRICS:
            value = entry.get(metric)
            if value is None or value == "":
                if metric != "train_l1" or step != 0:
                    raise ValueError(f"Missing {metric} at step {step}: {relative}")
                row[metric] = None
            else:
                number = float(value)
                if not math.isfinite(number) or number < 0:
                    raise ValueError(f"Invalid {metric} at step {step}: {relative}")
                row[metric] = number
        rows.append(row)
    steps = [r["step"] for r in rows]
    if not steps or steps[0] != 0 or steps[-1] != 10000 or any(a >= b for a, b in zip(steps, steps[1:])):
        raise ValueError(f"Training steps are incomplete, duplicated or nonmonotone: {relative}")
    if not set(MILESTONES).issubset(steps):
        raise ValueError(f"Frozen checkpoint milestones are absent from metrics.csv: {relative}")
    provenance = {"recipe": recipe, "demos": demos, "seed": seed, "training_run": relative,
                  "chunk_size": config["chunk_size"], "n_logged_rows": len(rows),
                  "normalization_sha256": hashlib.sha256(json.dumps(normalization, sort_keys=True).encode()).hexdigest(),
                  "source_sha256": {name: sha256(directory / name) for name in ("config.json", "summary.json", "stats.json", "metrics.csv")}}
    return rows, provenance


def load_screen(root, offline_only=False):
    all_rows, provenance, errors = [], [], []
    for recipe in RECIPES:
        try:
            rows, source = load_training(root, f"optimization/screen/{recipe}", recipe, 50, 42)
            all_rows.extend(rows)
            provenance.append(source)
        except (OSError, ValueError, KeyError) as exc:
            errors.append({"input": f"screen/{recipe}", "error": str(exc)})
    if errors:
        return None, errors
    if len({p["normalization_sha256"] for p in provenance}) != 1:
        return None, [{"input": "screen normalization", "error": "Screening recipes use different normalization statistics"}]
    online = []
    if not offline_only:
        lookup = {(r["recipe"], r["step"]): r for r in all_rows}
        for candidate in RECIPES + ["baseline_temporal"]:
            selection_path = root / f"optimization/selections/screen_{candidate}.json"
            try:
                selection = read_json(selection_path)
                if selection["candidate"] != candidate or selection["recipe"] not in RECIPES:
                    raise ValueError("Selection candidate/recipe mismatch")
                recipe = "baseline" if candidate == "baseline_temporal" else candidate
                if selection["recipe"] != recipe:
                    raise ValueError("Candidate points to the wrong training recipe")
                expected_flags = ["--temporal-ensemble"] if candidate == "baseline_temporal" else []
                if selection["policy_flags"] != expected_flags:
                    raise ValueError("Selection policy flags do not match candidate")
                milestone_rows = selection["milestones"]
                if sorted(r["step"] for r in milestone_rows) != MILESTONES:
                    raise ValueError("Candidate lacks the five frozen validation milestones")
                if selection["chosen"]["step"] not in MILESTONES:
                    raise ValueError("Selected checkpoint is not a frozen milestone")
                for milestone in milestone_rows:
                    step, summary = milestone["step"], milestone["valid_summary"]
                    output = root / milestone["valid_output"]
                    if sha256(output / "summary.json") != milestone["valid_summary_sha256"] or read_json(output / "summary.json") != summary:
                        raise ValueError("Stored validation summary differs from selection evidence")
                    if (not summary["complete"] or summary["planned_episodes"] != 20
                            or summary["executed_episodes"] != 20 or summary.get("error_episodes", 0)):
                        raise ValueError("Validation milestone is not a complete 20-episode run")
                    successes = int(summary["successes"])
                    rate, mean = float(summary["success_rate"]), summary["completion_steps_mean_success_only"]
                    if not 0 <= successes <= 20 or not math.isclose(rate, successes / 20, abs_tol=1e-10):
                        raise ValueError("Invalid validation success rate")
                    if (successes == 0 and mean is not None) or (successes > 0 and (mean is None or not math.isfinite(float(mean)) or not 20 <= float(mean) <= 400)):
                        raise ValueError("Invalid successful-episode mean completion steps")
                    record = {"candidate": candidate, "recipe": recipe, "demos": 50, "seed": 42, "step": step,
                        "successes": successes, "validation_episodes": 20, "success_rate": rate,
                        "completion_steps_mean_success_only": mean, "chosen_by_closed_loop_validation": step == selection["chosen"]["step"],
                        "checkpoint_sha256": milestone["checkpoint_sha256"], "valid_summary_sha256": milestone["valid_summary_sha256"],
                        "selection_sha256": sha256(selection_path), "policy_flags": selection["policy_flags"],
                        **{metric: lookup[(recipe, step)][metric] for metric in METRICS}}
                    online.append(record)
            except (OSError, ValueError, KeyError) as exc:
                errors.append({"input": f"screen selection/{candidate}", "error": str(exc)})
    if errors:
        return None, errors
    return {"rows": all_rows, "provenance": provenance, "online": online}, []


def aggregate_replicate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["recipe"], row["demos"])].append(row)
    aggregate, alignment = [], []
    for (recipe, demos), members in sorted(groups.items()):
        by_seed = {seed: {r["step"]: r for r in members if r["seed"] == seed} for seed in SEEDS}
        actual_seeds = sorted({r["seed"] for r in members})
        if actual_seeds != SEEDS or any(not by_seed[s] for s in SEEDS):
            raise ValueError(f"Replicate group requires all five fresh seeds: {recipe}/train{demos}")
        common = set.intersection(*[set(by_seed[s]) for s in SEEDS])
        if not set([0] + MILESTONES).issubset(common):
            raise ValueError("Replicates do not share all required checkpoint steps")
        for seed in SEEDS:
            alignment.append({"recipe": recipe, "demos": demos, "seed": seed,
                "steps_used_for_seed_mean": sorted(common), "additional_individual_steps": sorted(set(by_seed[seed]) - common),
                "rule": "Means/SD use exact common steps; individual curves retain all logged rows; no interpolation"})
        for step in sorted(common):
            for metric in METRICS:
                values = [by_seed[s][step][metric] for s in SEEDS]
                if all(value is None for value in values):
                    continue
                if any(value is None for value in values):
                    raise ValueError("A metric is present for only some seeds at a common step")
                aggregate.append({"recipe": recipe, "demos": demos, "step": step, "metric": metric,
                    "n_training_seeds": 5, "mean": statistics.mean(values), "sample_sd": statistics.stdev(values),
                    "minimum": min(values), "maximum": max(values)})
    return aggregate, alignment


def load_replicate(root):
    try:
        plan = read_json(root / "optimization/replicate_plan.json")
    except (OSError, ValueError) as exc:
        return None, [{"input": "replicate_plan", "error": str(exc)}]
    # Inference variants may share a recipe/training run. Count each training once.
    specifications = {}
    for model in plan["models"]:
        key = (model["candidate"]["recipe"], int(model["train_episodes"]), int(model["seed"]))
        specifications.setdefault(key, []).append(model["candidate"]["name"])
    rows, provenance, errors = [], [], []
    for (recipe, demos, seed), methods in sorted(specifications.items()):
        try:
            relative = f"optimization/replicate/{recipe}_train{demos}_seed{seed}"
            data, source = load_training(root, relative, recipe, demos, seed)
            source["inference_methods_sharing_training"] = sorted(set(methods))
            rows.extend(data)
            provenance.append(source)
        except (OSError, ValueError, KeyError) as exc:
            errors.append({"input": f"replicate/{recipe}_train{demos}_seed{seed}", "error": str(exc)})
    if errors or not rows:
        return None, errors or [{"input": "replicate", "error": "No planned replicate training runs"}]
    try:
        for recipe, demos in {(r["recipe"], r["demos"]) for r in provenance}:
            if len({r["normalization_sha256"] for r in provenance if r["recipe"] == recipe and r["demos"] == demos}) != 1:
                raise ValueError(f"Normalization differs between seeds within {recipe}/train{demos}")
        aggregate, alignment = aggregate_replicate(rows)
    except ValueError as exc:
        return None, [{"input": "replicate alignment", "error": str(exc)}]
    return {"rows": rows, "provenance": provenance, "aggregate": aggregate, "alignment": alignment}, []


def setup_plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 10, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})
    return plt


def export(fig, output, stem, fixture=False):
    if fixture:
        fig.text(.5, .5, "SYNTHETIC TEST — NOT EXPERIMENT", ha="center", va="center", rotation=25, rotation_mode="anchor",
                 fontsize=16, alpha=.35, color="#AA3333")
    fig.savefig(output / f"{stem}.png", dpi=600)
    fig.savefig(output / f"{stem}.pdf")
    fig.savefig(output / f"{stem}.svg")


def axes_offline(plt):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True, layout="constrained")
    for index, (ax, title) in enumerate(zip(axes, ["Training reconstruction (posterior z)", "Validation action chunk (z = 0)", "Validation first action (z = 0)"])):
        ax.set_ylabel("Normalized L1")
        ax.set_title(f"{chr(97 + index)}  {title}", loc="left")
        ax.grid(axis="y", alpha=.18)
        ax.set_ylim(bottom=0)
    axes[-1].set_xlabel("Training optimizer steps")
    return fig, axes


def plot_screen(data, output, fixture=False):
    # Contract: establish offline fitting, then separately inspect closed-loop
    # validation at the same saved steps; no claim that L1 estimates success rate.
    plt = setup_plotting()
    fig, axes = axes_offline(plt)
    for recipe in RECIPES:
        rows = [r for r in data["rows"] if r["recipe"] == recipe]
        for ax, metric in zip(axes, METRICS):
            usable = [r for r in rows if r[metric] is not None]
            ax.plot([r["step"] for r in usable], [r[metric] for r in usable], color=COLORS[recipe],
                    linewidth=1.25, label=LABELS[recipe])
    axes[0].legend(ncol=3, loc="upper right")
    fig.suptitle("Screening: 50 demonstrations, training seed 42", fontsize=11)
    fig.supxlabel("Training L1 is an interval average; validation uses the full validation set; no smoothing", fontsize=8)
    export(fig, output, "screen_offline_curves", fixture)
    plt.close(fig)
    figures = ["screen_offline_curves"]
    if data["online"]:
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.3), sharex=True, layout="constrained")
        for candidate in RECIPES + ["baseline_temporal"]:
            rows = sorted([r for r in data["online"] if r["candidate"] == candidate], key=lambda r: r["step"])
            style = "--" if candidate == "baseline_temporal" else "-"
            for ax, metric, scale in [(axes[0], "success_rate", 100), (axes[1], "completion_steps_mean_success_only", 1)]:
                values = [float("nan") if r[metric] is None else r[metric] * scale for r in rows]
                ax.plot([r["step"] for r in rows], values, marker="o", markersize=3.5,
                        linestyle=style, linewidth=1.2, color=COLORS[candidate], label=LABELS[candidate])
                chosen = next(r for r in rows if r["chosen_by_closed_loop_validation"])
                if chosen[metric] is not None:
                    ax.scatter([chosen["step"]], [chosen[metric] * scale], marker="*", s=75,
                               color=COLORS[candidate], edgecolors="white", linewidths=.4, zorder=5)
        axes[0].set_ylabel("Sustained success rate (%)")
        axes[0].set_ylim(-3, 103)
        axes[0].set_title("a  Closed-loop validation on 20 fixed initial states", loc="left")
        axes[0].legend(ncol=3, loc="best")
        axes[1].set_ylabel("Completion steps\n(successful episodes only)")
        success_step_means = [float(row["completion_steps_mean_success_only"]) for row in data["online"]
                              if row["completion_steps_mean_success_only"] is not None
                              and math.isfinite(float(row["completion_steps_mean_success_only"]))]
        step_upper = 10 * math.ceil(max(success_step_means) * 1.1 / 10) if success_step_means else 400
        axes[1].set_ylim(0, step_upper)
        axes[1].set_title("b  Completion time conditional on success", loc="left")
        axes[1].set_xscale("log")
        axes[1].set_xticks(MILESTONES, [str(s) for s in MILESTONES])
        axes[1].set_xlabel("Checkpoint training steps (log scale)")
        for ax in axes:
            ax.grid(axis="y", alpha=.18)
        fig.supxlabel("Stars: checkpoint selected by validation; missing time points: zero successes; no test outcomes", fontsize=8)
        export(fig, output, "screen_checkpoint_validation", fixture)
        plt.close(fig)
        figures.append("screen_checkpoint_validation")
    return figures


def plot_replicate(data, output, fixture=False):
    plt = setup_plotting()
    figures = []
    for recipe, demos in sorted({(r["recipe"], r["demos"]) for r in data["rows"]}):
        fig, axes = axes_offline(plt)
        individual = [r for r in data["rows"] if r["recipe"] == recipe and r["demos"] == demos]
        color = COLORS.get(recipe, "#4477AA")
        for ax, metric in zip(axes, METRICS):
            for seed in SEEDS:
                rows = [r for r in individual if r["seed"] == seed and r[metric] is not None]
                ax.plot([r["step"] for r in rows], [r[metric] for r in rows], color=color, alpha=.20, linewidth=.6)
            rows = [r for r in data["aggregate"] if r["recipe"] == recipe and r["demos"] == demos and r["metric"] == metric]
            x, mean, sd = [r["step"] for r in rows], [r["mean"] for r in rows], [r["sample_sd"] for r in rows]
            ax.fill_between(x, [m - d for m, d in zip(mean, sd)], [m + d for m, d in zip(mean, sd)], color=color, alpha=.18)
            ax.plot(x, mean, color=color, linewidth=1.5)
            # Show SD fully even where a symmetric descriptive band extends below zero.
            lower = min([0.0] + [m - d for m, d in zip(mean, sd)])
            ax.set_ylim(bottom=lower)
        fig.suptitle(f"{LABELS.get(recipe, recipe)}: {demos} demonstrations, five fresh training seeds", fontsize=11)
        fig.supxlabel("Thin lines: individual seeds; thick line/band: mean ± sample SD at common recorded steps", fontsize=8)
        stem = f"replicate_{recipe}_train{demos}_curves"
        export(fig, output, stem, fixture)
        plt.close(fig)
        figures.append(stem)
    return figures


def write_notes(output, figures, sources):
    text = ["# 第二轮 ACT 训练曲线", "",
        "图表只使用真实训练 CSV 和开发验证记录；本脚本不加载模型、不运行 GPU、不读取封存测试结果。输入哈希见 `provenance.json`，原始曲线数值见 CSV。", "",
        "`train_l1` 是训练区间内的重建 L1 平均值，使用训练时的后验潜变量；`val_prior_l1` 是推理设定 z=0 的验证动作块 L1；`val_first_action_l1` 仅衡量当前要执行的第一个动作。三者都在训练集统计量归一化后的动作空间计算，含义不同。", "",
        "动作块尾部的 padding 按训练器既定规则排除。不同 chunk 长度会改变动作块损失的目标范围；不能只凭较小的 chunk L1 宣称闭环更好。所有曲线保留记录值，不做平滑或插值。训练初始 step=0 没有训练 L1，保留为空而不是填 0。", "",
        "闭环图使用六个候选各自五个固定 checkpoint 的 valid20 结果。时间集成复用基线训练，因此没有虚构第六条独立训练曲线。星号标示根据验证闭环表现选定的 checkpoint；成功回合为零时，完成步数保持缺失。不同 checkpoint 的成功回合集合可能不同，完成步数低不一定代表策略整体更好。", "",
        "离线 L1 衡量示范附近的动作误差；闭环成功率还受误差累积、状态偏移与持续保持影响。两张图用于核对二者是否同步改善，不能将归一化 L1 直接换算成成功率。", "",
        "复验图按训练 recipe 与示范数分别绘制，使用种子 11、22、33、44、55 的均值 ± 样本标准差，不是置信区间。多个推理方法共享同一个训练运行时只计一次。均值与标准差仅在五个种子都存在的记录步计算；额外记录步仍保留在个体曲线和原始 CSV 中，详见 `replicate_step_alignment.csv`。", "",
        "20、50、100 条示范各自计算训练集归一化统计量，图的数值尺度不能直接作为跨数据量性能比较。需要用同初态、同成功判据的闭环结果比较。", ""]
    for stem in figures:
        text += [f"![{stem}]({stem}.png)", ""]
    text += [f"本次共引用 {len(sources)} 个独立训练运行。", ""]
    (output / "README_zh.md").write_text("\n".join(text), encoding="utf-8")


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory(prefix="pj7_training_curve_fixture_") as tmp:
        root = Path(tmp)
        for recipe in RECIPES:
            directory = root / f"optimization/screen/{recipe}"
            directory.mkdir(parents=True)
            write_json(directory / "config.json", {"steps": 10000, "seed": 42, "train_split": "train_50", "chunk_size": 10 if recipe == "chunk10" else 20})
            write_json(directory / "summary.json", {"status": "training_complete_fixture", "steps": 10000})
            write_json(directory / "stats.json", {"train_demos": [f"demo_{i}" for i in range(50)], "action_mean": [0], "action_std": [1], "state_mean": [0], "state_std": [1]})
            write_csv(directory / "metrics.csv", [{"step": step, "train_l1": None if step == 0 else .2,
                "val_prior_l1": .3, "val_first_action_l1": .4} for step in [0] + MILESTONES])
        selection_dir = root / "optimization/selections"
        selection_dir.mkdir()
        for candidate in RECIPES + ["baseline_temporal"]:
            milestones = []
            for i, step in enumerate(MILESTONES):
                out = root / f"optimization/synthetic_validation/{candidate}/{step}"
                out.mkdir(parents=True)
                summary = {"complete": True, "planned_episodes": 20, "executed_episodes": 20, "successes": i,
                    "success_rate": i / 20, "completion_steps_mean_success_only": 50 if i else None, "error_episodes": 0}
                write_json(out / "summary.json", summary)
                milestones.append({"step": step, "valid_output": str(out.relative_to(root)), "valid_summary": summary,
                                   "valid_summary_sha256": sha256(out / "summary.json"), "checkpoint_sha256": "fixture-only"})
            write_json(selection_dir / f"screen_{candidate}.json", {"candidate": candidate,
                "recipe": "baseline" if candidate == "baseline_temporal" else candidate,
                "policy_flags": ["--temporal-ensemble"] if candidate == "baseline_temporal" else [],
                "chosen": {"step": 10000}, "milestones": milestones})
        data, errors = load_screen(root)
        assert not errors and len(data["online"]) == 30 and len(data["provenance"]) == 5
        assert data["online"][0]["completion_steps_mean_success_only"] is None
        output = root / "figures"
        output.mkdir()
        assert len(plot_screen(data, output, fixture=True)) == 2
        for stem in ["screen_offline_curves", "screen_checkpoint_validation"]:
            assert all((output / f"{stem}.{suffix}").stat().st_size > 100 for suffix in ["png", "pdf", "svg"])
        replicate = [dict(row, seed=seed, stage="replicate") for seed in SEEDS for row in data["rows"] if row["recipe"] == "baseline"]
        aggregate, alignment = aggregate_replicate(replicate)
        assert len(alignment) == 5 and all(r["n_training_seeds"] == 5 and r["sample_sd"] == 0 for r in aggregate)
        plot_replicate({"rows": replicate, "aggregate": aggregate}, output, fixture=True)
        # An incomplete CSV must prevent formal output, rather than create a partial mean.
        (root / "optimization/screen/kl1/summary.json").unlink()
        assert load_screen(root)[1]
    print("PASS: five real-log schema checks, six-candidate/five-milestone mapping, missing-success gaps, exact five-seed alignment, incomplete-input rejection, CPU PNG/PDF/SVG rendering on isolated watermarked fixtures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, help="Default: optimization/report/training_curves")
    parser.add_argument("--stage", choices=["screen", "replicate", "all"], default="screen")
    parser.add_argument("--offline-only", action="store_true", help="Screen training curves only, without requiring checkpoint validation selections")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / "optimization/report/training_curves"
    output.mkdir(parents=True, exist_ok=True)
    screen = replicate = None
    errors = []
    if args.stage in {"screen", "all"}:
        screen, missing = load_screen(root, args.offline_only)
        errors.extend(missing)
    if args.stage in {"replicate", "all"}:
        replicate, missing = load_replicate(root)
        errors.extend(missing)
    if errors:
        write_json(output / "status.json", {"ready": False, "requested_stage": args.stage,
            "offline_only": args.offline_only, "errors": errors, "formal_figures_generated_this_call": False,
            "sealed_test_outcomes_read": False})
        print(json.dumps({"ready": False, "missing_or_invalid_inputs": len(errors), "details": str(output / "status.json")}, indent=2))
        raise SystemExit(2)
    figures, sources = [], []
    if screen:
        write_csv(output / "screen_training_curve_source.csv", screen["rows"])
        if screen["online"]:
            write_csv(output / "screen_offline_online_checkpoints.csv", screen["online"])
        figures += plot_screen(screen, output)
        sources += screen["provenance"]
    if replicate:
        write_csv(output / "replicate_training_curve_source.csv", replicate["rows"])
        write_csv(output / "replicate_curve_mean_sd.csv", replicate["aggregate"])
        write_csv(output / "replicate_step_alignment.csv", replicate["alignment"])
        figures += plot_replicate(replicate, output)
        sources += replicate["provenance"]
    write_notes(output, figures, sources)
    write_json(output / "provenance.json", {"sources": sources, "figures": figures,
        "normalized_l1_is_not_closed_loop_success": True, "different_demo_counts_have_separate_train_normalization": True,
        "replicate_uncertainty": "sample SD across five unique training seeds, not confidence intervals",
        "sealed_test_outcomes_read": False})
    write_json(output / "status.json", {"ready": True, "requested_stage": args.stage, "offline_only": args.offline_only,
        "formal_figures_generated_this_call": True, "figures": figures, "sealed_test_outcomes_read": False})
    print(json.dumps({"ready": True, "output": str(output), "figures": figures}, indent=2))


if __name__ == "__main__":
    main()
