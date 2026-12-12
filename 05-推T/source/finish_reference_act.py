"""Freeze inputs, run three ACT seeds serially, then perform paired evaluation."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from reference_act import (
    ROOT, REFERENCE_ROOT, DATASET_ROOT, MODEL_OPTIONS, PROTOCOL,
    ReferencePolicy, configure_runtime, evaluate_policy,
)
from correction_data import freeze_accepted, load_snapshot, sha256, write_json
from mini_wam.data import ActDataset, NormalizationStats
from mini_wam.data.image_cache import NormalizedImageCache, build_image_cache


WORK_ROOT = Path(os.environ.get("PJ7_WORK_ROOT", str(ROOT / "runs")))
ASSESSMENT = ROOT / "runs/reference_recipe_20261129"
IMAGE_CACHE = WORK_ROOT / "cache/act_pusht_normalized_20261129"
TRAINING_SEEDS = [11, 22, 33]
REFERENCE_LOCAL = WORK_ROOT / "runs/act_pusht_reference_seed0_20261129_40k"
REFERENCE_OUTPUT = REFERENCE_ROOT / "outputs/local_20261129/train_seed0_40k"


def freeze_json(path, contents):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != contents:
            raise ValueError(f"Frozen experiment specification changed: {path}")
        return
    write_json(path, contents)


def prepare_inputs():
    ASSESSMENT.mkdir(parents=True, exist_ok=True)
    development_path = ASSESSMENT / "development_seeds.json"
    final_path = ASSESSMENT / "final_test_seeds.json"
    freeze_json(development_path, {"purpose": "checkpoint and training-seed selection",
                                   "seeds": list(range(10000, 10020))})
    freeze_json(final_path, {"purpose": "paired final evaluation after frozen model selection",
                             "seeds": list(range(910000, 910050))})
    snapshot = ASSESSMENT / "accepted_human_snapshot.json"
    if not snapshot.exists():
        freeze_accepted(ROOT / "data/human_corrections", snapshot)
    corrections = load_snapshot(snapshot)
    specification = {
        "training_seeds": TRAINING_SEEDS, "steps_per_seed": 40000,
        "batch_size": 64, "model": MODEL_OPTIONS, "protocol": PROTOCOL,
        "human_sampling_fraction": .20,
        "accepted_human_episodes": len(corrections),
        "accepted_human_frames": sum(len(episode.actions) for episode in corrections),
        "snapshot_sha256": sha256(snapshot),
        "development_seeds_sha256": sha256(development_path),
        "final_seeds_sha256": sha256(final_path),
        "selection_rule": "development hold90 successes, mean final coverage, earlier checkpoint, lower training seed",
        "threshold_decision": "90% held 10 steps is primary; 95% held 10 steps is reported alongside it",
        "threshold_reason": "user allowed a small reduction; prior user runs struggled at 95%; released policy locally reached instantaneous >95% in 13/50 review scenes",
        "precision": "float32", "image_cache": str(IMAGE_CACHE),
    }
    freeze_json(ASSESSMENT / "plan.json", specification)
    configure_runtime(11)
    if not IMAGE_CACHE.exists():
        normalization = NormalizationStats.from_audit_file(REFERENCE_ROOT / "artifacts/act/data_audit.json")
        public = ActDataset(DATASET_ROOT, list(range(206)), normalization)
        build_image_cache(public, IMAGE_CACHE)
        del public
    NormalizedImageCache(IMAGE_CACHE, DATASET_ROOT, 25650)
    print(json.dumps({"inputs_frozen": True, "assessment": str(ASSESSMENT),
                      "human_episodes": len(corrections), "image_cache": str(IMAGE_CACHE)}), flush=True)
    return snapshot, development_path, final_path


def wait_for_reference():
    log = REFERENCE_LOCAL / "train_metrics.csv"
    marker = REFERENCE_OUTPUT / "completed.json"
    while not marker.is_file():
        age = time.time() - log.stat().st_mtime if log.is_file() else float("inf")
        if age > 900:
            raise RuntimeError("Reference training is not progressing; inspect its log and resume it first")
        time.sleep(20)


def verify_reference_training():
    source_completion = REFERENCE_OUTPUT / "completed.json"
    if not source_completion.is_file():
        raise RuntimeError("The reference 40,000-step experiment must finish before the user runs start")
    source = json.loads(source_completion.read_text())
    if not source.get("completed") or source.get("step") != 40000:
        raise ValueError("The reference experiment completion marker is incomplete")
    if sha256(REFERENCE_OUTPUT / "checkpoints/last.pt") != source["checkpoint_sha256"]:
        raise ValueError("Reference last checkpoint checksum mismatch")
    selection = json.loads((REFERENCE_OUTPUT / "selection.json").read_text())
    selected = next(row for row in selection["candidates"] if row["step"] == selection["best_step"])
    best = REFERENCE_OUTPUT / "checkpoints/best.pt"
    if sha256(best) != selected["checkpoint_sha256"]:
        raise ValueError("Reference selected checkpoint checksum mismatch")
    return best, selected, source


def review_reference_training(best, selected, source):
    review = REFERENCE_OUTPUT / "fresh_review"
    review.mkdir(exist_ok=True)
    scenes = REFERENCE_ROOT / "reports/act/fresh50_20260918/scenes.json"
    freeze_json(review / "specification.json",
                {"checkpoint_sha256": selected["checkpoint_sha256"],
                 "best_step": selected["step"], "scenes_sha256": sha256(scenes),
                 "thresholds": [.87, .95]})
    write_json(ASSESSMENT / "state.json", {"phase": "reference_fresh_review",
                                          "reference_best_step": selected["step"]})
    results = {}
    for threshold in ("0.87", "0.95"):
        output = review / threshold.replace(".", "")
        result_path = output / "results.json"
        if not result_path.exists():
            command = [sys.executable, "-c",
                       "import torch,runpy; torch.set_num_threads(4); "
                       "torch.backends.cudnn.benchmark=False; "
                       "torch.backends.cudnn.deterministic=True; "
                       "torch.use_deterministic_algorithms(True); "
                       "runpy.run_path('scripts/evaluate_act.py',run_name='__main__')",
                       "--checkpoint", str(best), "--scenes", str(scenes), "--split", "review",
                       "--success-coverage", threshold, "--output-dir", str(output), "--device", "cuda"]
            if threshold == "0.87":
                command.append("--save-videos")
            subprocess.run(command, cwd=REFERENCE_ROOT, check=True)
        data = json.loads(result_path.read_text())
        expected_videos = threshold == "0.87"
        if (data["summary"]["episode_count"] != 50 or
                data["protocol"]["strict_success_coverage"] != float(threshold) or
                data["protocol"]["videos_saved"] != expected_videos or
                expected_videos and len(list((output / "videos").glob("*.mp4"))) != 50):
            raise ValueError("Reference review result is incomplete")
        results[threshold] = data["summary"]
        print(f"REFERENCE_FRESH_REVIEW {threshold}: {data['summary']['success_count']}/50", flush=True)
    freeze_json(review / "summary.json", {"checkpoint_sha256": selected["checkpoint_sha256"],
                                         "best_step": selected["step"], "training": source,
                                         "review": results})


def train_all(snapshot, development_path):
    runs = []
    for seed in TRAINING_SEEDS:
        output = ROOT / f"runs/reference166_human_seed{seed}_20261129_40k"
        completed = output / "completed.json"
        if not completed.exists():
            output.parent.mkdir(parents=True, exist_ok=True)
            write_json(ASSESSMENT / "state.json", {"phase": "training", "seed": seed,
                                                  "run": str(output), "target_steps": 40000})
            command = [sys.executable, str(ROOT / "train_reference_act.py"),
                       "--snapshot", str(snapshot), "--output", str(output),
                       "--development-seeds", str(development_path),
                       "--image-cache", str(IMAGE_CACHE), "--seed", str(seed)]
            if (output / "last.pt").exists():
                command.append("--resume")
            print(f"TRAINING_SEED_STARTED {seed} {output}", flush=True)
            with (ASSESSMENT / f"train_seed{seed}.log").open("a", encoding="utf-8") as handle:
                subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
        receipt = json.loads(completed.read_text())
        if not receipt.get("complete") or receipt["steps"] != 40000:
            raise ValueError(f"Training seed {seed} did not finish its full budget")
        if sha256(output / "best.pt") != receipt["best_sha256"]:
            raise ValueError("Selected checkpoint changed after training")
        selection = json.loads((output / "selection.json").read_text())
        best = next(candidate for candidate in selection["candidates"]
                    if candidate["step"] == selection["best_step"])
        runs.append({"seed": seed, "run": str(output), "best_step": best["step"],
                     "checkpoint_sha256": receipt["best_sha256"], "development": best["summary"]})
        print(f"TRAINING_SEED_COMPLETE {seed} best_step={best['step']}", flush=True)
    selected = max(runs, key=lambda item: (item["development"]["hold90_successes"],
                    item["development"]["mean_final_coverage"], -item["best_step"], -item["seed"]))
    freeze_json(ASSESSMENT / "selection_frozen.json", {"runs": runs, "selected": selected,
                                                      "final_results_used_for_selection": False})
    return runs, selected


def smoke_training(snapshot):
    from train_reference_act import source_hashes
    sys.path.insert(0, str(REFERENCE_ROOT / "scripts"))
    from validate_act_colab import exact
    output = ASSESSMENT / "adapter_smoke"
    output.mkdir(exist_ok=True)
    receipt = output / "passed.json"
    sources = source_hashes()
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if record.get("passed") and record.get("source_hashes") == sources:
            return
    work = Path(tempfile.mkdtemp(prefix="attempt-", dir=output))
    scenes = work / "scenes.json"
    write_json(scenes, {"seeds": [10000], "purpose": "mechanical smoke; not a performance test"})
    write_json(ASSESSMENT / "state.json", {"phase": "adapter_smoke", "run": str(work)})
    base = [sys.executable, str(ROOT / "train_reference_act.py"),
            "--snapshot", str(snapshot), "--development-seeds", str(scenes),
            "--image-cache", str(IMAGE_CACHE), "--steps", "5", "--warmup-steps", "1",
            "--checkpoint-every", "2", "--evaluate-every", "5"]
    with (work / "smoke.log").open("w", encoding="utf-8") as handle:
        for name, extra in (("continuous", []), ("resumed", ["--stop-after-step", "2"]),
                            ("resumed", ["--resume"])):
            subprocess.run([*base, "--output", str(work / name), *extra],
                           stdout=handle, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
    continuous, resumed = [torch.load(work / run / "last.pt", map_location="cpu", weights_only=True)
                           for run in ("continuous", "resumed")]
    fields = ("model", "optimizer", "scheduler", "step", "sampler_rng",
              "random_states", "human_samples_seen", "best_step",
              "validation_history", "experiment_identity")
    for key in fields:
        exact(continuous[key], resumed[key], key)
    step5_paths = [work / run / "development/step_0000005/episode_10000.json"
                   for run in ("continuous", "resumed")]
    assert json.loads(step5_paths[0].read_text()) == json.loads(step5_paths[1].read_text())
    write_json(receipt, {"passed": True, "attempt": str(work), "source_hashes": sources,
                         "equal_fields": list(fields), "equal_rollout": True,
                         "continuous_steps": 5, "resumed_steps": [2, 3]})
    print("USER_ADAPTER_SMOKE_PASSED", flush=True)


def policy_definitions(runs):
    definitions = [
        {"name": "old50", "label": "原 ACT 50 条", "kind": "legacy", "horizon": 5,
         "checkpoint": ROOT / "runs/retrain50_seed42_20261128_20k/best.pt",
         "sha256": "3c50e91b5417c4f43448e57503cab76dd54bcdf6e9b1de39078fcb62690e9892"},
        {"name": "old166", "label": "原 ACT 166 条", "kind": "legacy", "horizon": 5,
         "checkpoint": ROOT / "runs/improve166_seed42_20261128_50k/last.pt",
         "sha256": "2132b4b90d630d739f7a4dea73b1201189b577764327c855e8d0393a10948eba"},
        {"name": "released_reference", "label": "仓库发布模型", "kind": "reference",
         "checkpoint": REFERENCE_ROOT / "artifacts/studio/models/act_step_30000.pt",
         "audit": REFERENCE_ROOT / "artifacts/act/data_audit.json",
         "sha256": "e12c51f026eb19e56c3602aff14907ff55c0e8859606ef416bf150961bef0fb1"},
        {"name": "local_reference", "label": "本机复现 206 条", "kind": "reference",
         "checkpoint": REFERENCE_ROOT / "outputs/local_20261129/train_seed0_40k/checkpoints/best.pt",
         "audit": REFERENCE_ROOT / "artifacts/act/data_audit.json"},
    ]
    definitions.extend({"name": f"new_seed{item['seed']}", "label": f"新 ACT 种子 {item['seed']}",
                        "kind": "reference", "checkpoint": Path(item["run"]) / "best.pt",
                        "audit": Path(item["run"]) / "normalization.json"} for item in runs)
    return definitions


def final_evaluation(runs, final_path):
    from pusht_act import ACTPolicy
    seeds = json.loads(final_path.read_text())["seeds"]
    results = []
    for item in policy_definitions(runs):
        configure_runtime(42)
        checkpoint = item["checkpoint"]
        digest = sha256(checkpoint)
        if "sha256" in item and item["sha256"] != digest:
            raise ValueError(f"Evaluation checkpoint failed checksum: {item['name']}")
        write_json(ASSESSMENT / "state.json", {"phase": "final_evaluation", "policy": item["name"]})
        if item["kind"] == "legacy":
            policy = ACTPolicy(checkpoint, device="cuda", execution_horizon=item["horizon"])
        else:
            policy = ReferencePolicy(checkpoint, item["audit"])
        summary = evaluate_policy(policy, seeds, ASSESSMENT / "final" / item["name"],
                                  checkpoint_hash=digest, save_video_seeds=seeds[:5])
        results.append({"name": item["name"], "label": item["label"],
                        "checkpoint": str(checkpoint), "checkpoint_sha256": digest, **summary})
        write_json(ASSESSMENT / "final_results.json", results)
        del policy
        torch.cuda.empty_cache()
    return results


def audit_results(results):
    initial_states = {}
    checked = 0
    known_seeds = set(json.loads((ASSESSMENT / "final_test_seeds.json").read_text())["seeds"])
    for result in results:
        seen = set()
        counts = {"hold90_successes": 0, "hold95_successes": 0,
                  "final_hold90_successes": 0, "final_hold95_successes": 0, "ever_gt87_successes": 0}
        for path in sorted((ASSESSMENT / "final" / result["name"]).glob("episode_*.json")):
            row = json.loads(path.read_text())
            seed = row["seed"]
            assert seed not in seen
            seen.add(seed)
            initial = row["initial_state"]
            if seed in initial_states and initial_states[seed] != initial:
                raise AssertionError("Paired policies started from different states")
            initial_states[seed] = initial
            coverages = np.asarray([step["coverage"] for step in row["trace"]])
            actions = np.asarray([step["action"] for step in row["trace"]])
            assert len(coverages) == 300 and np.isfinite(coverages).all()
            assert actions.shape == (300, 2) and np.isfinite(actions).all()
            assert actions.min() >= 0 and actions.max() <= 512
            assert [step["step"] for step in row["trace"]] == list(range(1, 301))
            assert row["steps"] == 300
            assert row["max_coverage"] == float(coverages.max())
            assert row["final_coverage"] == float(coverages[-1])
            assert row["ever_gt87"] == bool(coverages.max() > .87)
            counts["ever_gt87_successes"] += row["ever_gt87"]
            for threshold, key in ((.90, "hold90"), (.95, "hold95")):
                sums = np.convolve((coverages >= threshold).astype(int), np.ones(10, dtype=int), mode="valid")
                crossings = np.flatnonzero(sums == 10)
                assert bool(len(crossings)) == row[key]["success"]
                expected = int(crossings[0]) + 10 if len(crossings) else None
                assert expected == row[key]["completion_steps"]
                assert bool((coverages[-10:] >= threshold).all()) == row[key]["final_hold_success"]
                counts[f"{key}_successes"] += row[key]["success"]
                counts[f"final_{key}_successes"] += row[key]["final_hold_success"]
            checked += 1
        assert seen == known_seeds and len(seen) == result["episodes"]
        assert all(result[key] == count for key, count in counts.items())
    receipt = {"passed": True, "episodes_checked": checked, "paired_initial_states": len(initial_states),
               "independent_method": "10-step integer convolution of saved coverage masks",
               "policies": len(results)}
    write_json(ASSESSMENT / "metric_audit.json", receipt)


def analyze_failures(results, selected):
    report = {}
    chosen_examples = {}
    for result in results:
        output = ASSESSMENT / "final" / result["name"]
        rows = [json.loads(path.read_text()) for path in sorted(output.glob("episode_*.json"))]
        categories = {
            "never_reached_90": [r for r in rows if r["max_coverage"] < .90],
            "reached_90_not_held": [r for r in rows if r["max_coverage"] >= .90
                                    and not r["hold90"]["success"]],
            "held_90_then_lost": [r for r in rows if r["hold90"]["success"]
                                  and not r["hold90"]["final_hold_success"]],
            "held_90_at_end": [r for r in rows if r["hold90"]["final_hold_success"]],
        }
        assert sum(map(len, categories.values())) == result["episodes"]
        report[result["name"]] = {
            category: {"count": len(examples), "seeds": [e["seed"] for e in examples],
                       "mean_max_to_final_drop": float(np.mean(
                           [e["max_coverage"] - e["final_coverage"] for e in examples]))
                       if examples else None}
            for category, examples in categories.items()}
        if result["name"] == f"new_seed{selected['seed']}":
            for category, examples in categories.items():
                if examples:
                    chosen = max(examples, key=lambda e: (
                        (e["max_coverage"] - e["final_coverage"])
                        if category == "held_90_then_lost" else e["max_coverage"], -e["seed"]))
                    chosen_examples[category] = {key: chosen[key] for key in
                                                  ("seed", "max_coverage", "final_coverage", "hold90", "hold95")}
    write_json(ASSESSMENT / "failure_analysis.json", {
        "definitions": "coverage trace categories; contact-level causes are not inferred automatically",
        "policies": report, "selected_model_examples": chosen_examples,
    })
    return chosen_examples


def export_examples(selected, cases):
    if not cases:
        return
    checkpoint = Path(selected["run"]) / "best.pt"
    configure_runtime(42)
    policy = ReferencePolicy(checkpoint, Path(selected["run"]) / "normalization.json")
    seeds = [case["seed"] for case in cases.values()]
    output = ASSESSMENT / "selected_examples"
    evaluate_policy(policy, seeds, output, checkpoint_hash=selected["checkpoint_sha256"],
                    save_video_seeds=seeds)
    checks = []
    for seed in seeds:
        name = f"episode_{seed}.json"
        initial = json.loads((ASSESSMENT / "final" / f"new_seed{selected['seed']}" / name).read_text())
        rendered = json.loads((output / name).read_text())
        saved_actions = np.asarray([row["action"] for row in initial["trace"]])
        shown_actions = np.asarray([row["action"] for row in rendered["trace"]])
        saved_coverage = np.asarray([row["coverage"] for row in initial["trace"]])
        shown_coverage = np.asarray([row["coverage"] for row in rendered["trace"]])
        if (initial["initial_state"] != rendered["initial_state"] or
                not np.array_equal(saved_actions, shown_actions) or
                not np.allclose(saved_coverage, shown_coverage, atol=1e-12, rtol=0) or
                initial["hold90"] != rendered["hold90"] or initial["hold95"] != rendered["hold95"]):
            raise AssertionError(f"Selected example does not reproduce its scored episode: {seed}")
        checks.append({"seed": seed, "exact_actions": True, "equal_success_metrics": True,
                       "max_coverage_difference": float(np.abs(saved_coverage - shown_coverage).max())})
    write_json(output / "video_audit.json", {"passed": True, "coverage_absolute_tolerance": 1e-12,
                                            "episodes": checks})


def write_figures(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager
    chinese_font = Path("/mnt/c/Windows/Fonts/msyh.ttc")
    if chinese_font.exists():
        fontManager.addfont(str(chinese_font))
        plt.rcParams["font.family"] = FontProperties(fname=chinese_font).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    labels = [item["label"].replace(" ", "\n", 1) for item in results]
    positions = np.arange(len(results))
    fig, axes = plt.subplots(1, 2, figsize=(17, 6), layout="constrained")
    for offset, key, label, color in ((-.18, "hold90_successes", "90% 覆盖率保持 10 步", "#237a89"),
                                       (.18, "hold95_successes", "95% 覆盖率保持 10 步", "#cf743c")):
        values = [100 * item[key] / item["episodes"] for item in results]
        bars = axes[0].bar(positions + offset, values, width=.34, label=label, color=color)
        axes[0].bar_label(bars, labels=[f"{item[key]}/50" for item in results], padding=3, fontsize=9)
    axes[0].set(title="相同 50 个新初态的持续成功率", ylabel="成功率（%）", ylim=(0, 105), xticks=positions, xticklabels=labels)
    axes[0].legend(loc="upper left", fontsize=10)
    for key, label, color in (("mean_max_coverage", "平均最高覆盖率", "#237a89"),
                              ("mean_final_coverage", "第 300 步平均覆盖率", "#cf743c")):
        axes[1].plot(positions, [100 * item[key] for item in results], marker="o", label=label, color=color)
    axes[1].set(title="推近目标与最后保持的表现", ylabel="覆盖率（%）", ylim=(0, 105), xticks=positions, xticklabels=labels)
    axes[1].legend(loc="upper left", fontsize=10)
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    fig.savefig(ASSESSMENT / "方法效果比较.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for axis, seed in zip(axes, TRAINING_SEEDS):
        run = ROOT / f"runs/reference166_human_seed{seed}_20261129_40k"
        with (run / "train_metrics.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        validation = json.loads((run / "validation_metrics.json").read_text())
        axis.plot([int(row["step"]) for row in rows], [float(row["action_l1"]) for row in rows],
                  label="训练动作 L1", color="#237a89", alpha=.8)
        axis.plot([row["step"] for row in validation], [row["val_prior_l1"] for row in validation],
                  label="验证动作 L1，z=0", color="#cf743c")
        axis.set(title=f"训练种子 {seed}", xlabel="参数更新次数", ylabel="标准化动作误差")
        axis.grid(alpha=.2)
        axis.legend()
    fig.savefig(ASSESSMENT / "三种子训练曲线.png", dpi=180)
    plt.close(fig)


def finish_records(results, selected):
    from summarize_reference_recipe import write_results

    selected_run = Path(selected["run"])
    active = {"checkpoint": str((selected_run / "best.pt").relative_to(ROOT)),
              "audit": str((selected_run / "normalization.json").relative_to(ROOT)),
              "checkpoint_sha256": selected["checkpoint_sha256"], "seed": selected["seed"],
              "checkpoint_step": selected["best_step"], "execution_horizon": 4,
              "selection_record": str((ASSESSMENT / "selection_frozen.json").relative_to(ROOT)),
              "primary_coverage": .90, "hold_steps": 10, "strict_coverage": .95,
              "architecture": "act_v1"}
    write_json(ROOT / "current_reference_policy.json", active)
    new_results = [item for item in results if item["name"].startswith("new_seed")]
    repeated = {"training_seeds": TRAINING_SEEDS, "episodes_per_seed": 50}
    for key in ("hold90_successes", "hold95_successes"):
        rates = np.asarray([item[key] / 50 for item in new_results])
        repeated[key] = {"mean_rate": float(rates.mean()), "sample_std_rate": float(rates.std(ddof=1)),
                         "individual_rates": rates.tolist()}
    write_json(ASSESSMENT / "multi_seed_summary.json", repeated)
    write_results(ASSESSMENT, REFERENCE_OUTPUT, results, selected, repeated)
    write_json(ASSESSMENT / "state.json", {"phase": "complete", "complete": True,
                                          "selected_seed": selected["seed"], "selected_step": selected["best_step"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--wait-for-reference", action="store_true")
    args = parser.parse_args()
    lock_path = WORK_ROOT / "runs/act_pusht_user_workflow.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "An ACT Push-T workflow is already active. Read its state instead.\n")
        snapshot, development_path, final_path = prepare_inputs()
        if args.prepare_only:
            return
        state = ASSESSMENT / "state.json"
        try:
            if args.wait_for_reference and not (REFERENCE_OUTPUT / "completed.json").is_file():
                write_json(state, {"phase": "waiting_for_reference", "pid": os.getpid()})
                wait_for_reference()
            review_reference_training(*verify_reference_training())
            smoke_training(snapshot)
            runs, selected = train_all(snapshot, development_path)
            results = final_evaluation(runs, final_path)
            audit_results(results)
            examples = analyze_failures(results, selected)
            export_examples(selected, examples)
            write_figures(results)
            finish_records(results, selected)
        except Exception as exc:
            previous = json.loads(state.read_text()) if state.is_file() else {}
            write_json(state, {"phase": "error", "previous": previous,
                               "error": f"{type(exc).__name__}: {exc}"})
            raise
        print("REFERENCE_RECIPE_WORKFLOW_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
