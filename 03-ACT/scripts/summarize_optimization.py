"""Summarize completed optimization runs without pooling repeated initial states.

Default input: optimization/run_registry.json and replicate_plan.json.
Until registry.complete and the runner's final-stage status are complete, only
status/missing-item reports are written;
sealed evaluation outcomes are not opened. Use --status-only to enforce that.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SEEDS = [11, 22, 33, 44, 55]
EVALUATIONS = {"newholdout60": 60, "random200": 200}


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else default


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def json_write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def csv_write(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row)) or ["status"]
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def resolve(root, path):
    path = Path(path)
    return path if path.is_absolute() else Path(root) / path


def descriptives(values):
    values = [float(v) for v in values]
    if not values:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite metric")
    return {"n": len(values), "mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else None,
            "min": min(values), "max": max(values)}


def model_key(row):
    return (row["method"], int(row["demos"]), int(row["seed"]))


def expected_models(plan, registry):
    if plan and plan.get("models"):
        return [{"method": r["candidate"]["name"], "demos": r["train_episodes"],
                 "seed": r["seed"], "roles": r["roles"]} for r in plan["models"]]
    return [{k: r[k] for k in ("method", "demos", "seed", "roles") if k in r} for r in registry.get("runs", [])]


def validate_registry(registry, plan, selection, final_protocol, final_results):
    """Check frozen metadata before interpreting final evaluation outcomes."""
    if registry.get("schema_version") != 1 or selection.get("final_outcomes_used") is not False:
        raise ValueError("Unsupported registry or selection was not frozen before testing")
    if final_protocol.get("no_training_or_selection_after_final") is not True:
        raise ValueError("Final protocol does not freeze training and selection")
    if final_results.get("complete") is not True or final_results.get("no_model_selected_using_final_results") is not True:
        raise ValueError("Final results must be complete without post-test selection")
    expected = expected_models(plan, registry)
    expected_map = {model_key(r): r for r in expected}
    selected_map = {(r["candidate"], int(r["train_episodes"]), int(r["seed"])): r for r in selection["models"]}
    result_map = {(r["candidate"], int(r["train_episodes"]), int(r["seed"])): r for r in final_results["models"]}
    registry_map = {model_key(r): r for r in registry["runs"]}
    if (len(expected_map) != len(expected) or len(selected_map) != len(selection["models"])
            or len(registry_map) != len(registry["runs"]) or len(result_map) != len(final_results["models"])):
        raise ValueError("Duplicate model/size/seed records would double-count shared models")
    if not registry_map or not set(registry_map) == set(expected_map) == set(selected_map) == set(result_map):
        raise ValueError("Registry, replication plan, selection and final results describe different models")
    for key, run in registry_map.items():
        selected, result, expected_row = selected_map[key], result_map[key], expected_map[key]
        if run.get("stage") != "final" or key[1] not in {20, 50, 100} or key[2] not in EXPECTED_SEEDS:
            raise ValueError(f"Unexpected final stage, demonstration count or seed: {key}")
        chosen = selected["chosen"]
        for field in ("checkpoint", "checkpoint_sha256", "step"):
            if run[field] != chosen[field] or run[field] != result[field]:
                raise ValueError(f"Registry differs from pre-test checkpoint selection: {key}/{field}")
        if final_protocol["selected_checkpoint_sha256"].get(run["checkpoint"]) != run["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint not present in frozen final protocol: {key}")
        if run["training_run"] != selected["training_output"]:
            raise ValueError(f"Shared-training provenance mismatch: {key}")
        if run["policy_flags"] != selected["policy_flags"] or run["policy_flags"] != result["policy_flags"]:
            raise ValueError(f"Policy execution flags changed after selection: {key}")
        if not set(run["roles"]) == set(selected["roles"]) == set(expected_row["roles"]) == set(result["roles"]):
            raise ValueError(f"Model roles differ; winner/baseline sharing is ambiguous: {key}")
        expected_evaluations = {"newholdout60", "random200"} if key[1] == 50 else {"newholdout60"}
        if set(run["evals"]) != expected_evaluations:
            raise ValueError(f"Unexpected evaluation set for {key[1]} demonstrations: {key}")
        for evaluation, path in run["evals"].items():
            label = "holdout60" if evaluation == "newholdout60" else evaluation
            if result[label]["output"] != path:
                raise ValueError(f"Registry evaluation output differs from final results: {key}/{evaluation}")
    ids = {r["model_id"] for r in selection["models"]}
    ids50 = {r["model_id"] for r in selection["models"] if int(r["train_episodes"]) == 50}
    if set(final_protocol["holdout60_models"]) != ids or set(final_protocol["random200_models"]) != ids50:
        raise ValueError("Final protocol model lists do not match the 20/50/100 demonstration plan")
    if final_protocol["deployment_model_id_selected_before_final"] != selection["deployment_model_id"]:
        raise ValueError("Deployment model selection changed after testing")
    return result_map


def build_status(root, plan, registry, runner_status):
    runs = {model_key(r): r for r in registry.get("runs", [])}
    if len(runs) != len(registry.get("runs", [])):
        raise ValueError("Duplicate model/size/seed entries in run_registry")
    rows = []
    for expected in expected_models(plan, registry):
        key = model_key(expected)
        model_id = f"{key[0]}_train{key[1]}_seed{key[2]}"
        registered = runs.get(key)
        for evaluation in EVALUATIONS:
            if evaluation == "random200" and key[1] != 50:
                continue
            label = "holdout60" if evaluation == "newholdout60" else evaluation
            job = runner_status.get("jobs", {}).get(f"final_{model_id}_{label}", {})
            output = registered.get("evals", {}).get(evaluation) if registered else None
            output = output or job.get("output") or f"optimization/final/{model_id}/{label}"
            exists = (resolve(root, output) / "summary.json").is_file()
            status = "registered_complete" if registered and exists else job.get("status", "not_started")
            if registered and not exists:
                status = "registered_but_missing_summary"
            rows.append(dict(expected, evaluation=evaluation, expected_episodes=EVALUATIONS[evaluation],
                             output=output, status=status, registered=registered is not None,
                             summary_exists=exists, error=job.get("error")))
    return rows


def episode_id(row):
    value = row.get("initial_state_id", row.get("demo_id"))
    if not value:
        raise ValueError("Episode row has no stable initial-state identifier")
    return str(value)


def fingerprint_states(protocol):
    result = {}
    for entry in protocol["initial_states"]:
        identity = str(entry.get("id", entry.get("demo_id")))
        state_hash = entry.get("state_sha256_float64_le", entry.get("state_sha256"))
        xml_hash = entry.get("model_xml_sha256")
        if identity in result or not state_hash or not xml_hash:
            raise ValueError("Missing or duplicate initial-state fingerprint")
        result[identity] = hashlib.sha256(json.dumps([identity, state_hash, xml_hash]).encode()).hexdigest()
    return result


def trace_statistics(path):
    """Stream trace aggregates; never retain hundreds of thousands of action rows."""
    groups = {}
    if not Path(path).is_file():
        return groups
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            identity = row.get("initial_state_id", row.get("demo_id"))
            if identity is None:
                continue
            acc = groups.setdefault(str(identity), {"trace_rows": 0, "max_height": None,
                         "max_streak": 0, "any_nonfinite": False})
            acc["trace_rows"] += 1
            height = row.get("height_above_table_m")
            if height is not None and math.isfinite(float(height)):
                acc["max_height"] = float(height) if acc["max_height"] is None else max(acc["max_height"], float(height))
            else:
                acc["any_nonfinite"] = True
            acc["max_streak"] = max(acc["max_streak"], int(row.get("success_streak", 0)))
            acc["any_nonfinite"] |= row.get("finite") is False
    return groups


def failure_category(row, trace=None):
    if row["status"] == "success":
        return "sustained_success"
    reason = str(row.get("failure_reason") or "").lower()
    if row["status"] == "error":
        return "runtime_error"
    if "nonfinite" in reason or "invalid_policy" in reason or (trace and trace["any_nonfinite"]):
        return "numerical_or_policy_failure"
    if row["status"] == "failure":
        return "early_termination_or_other_failure"
    if trace and trace["trace_rows"] and trace.get("complete", True):
        height = trace["max_height"]
        if height is not None:
            return "transient_lift_no_hold" if height > 0.04 else "never_crossed_height_threshold"
    # Summary evidence is an explicit fallback when a trajectory file is missing.
    height = row.get("max_cube_height_above_table_m")
    if height is not None:
        return "transient_lift_no_hold" if float(height) > 0.04 else "never_crossed_height_threshold"
    if trace and trace["max_height"] is not None and trace["max_height"] > 0.04:
        return "transient_lift_no_hold"
    return "unclassified_missing_trace"


def load_evaluation(root, run, evaluation, frozen_inputs=None, expected_summary_hash=None):
    output = resolve(root, run["evals"][evaluation])
    summary = read_json(output / "summary.json")
    protocol = read_json(output / "protocol.json")
    episodes = read_json(output / "episodes.json")
    if not summary or not summary.get("complete") or protocol is None or episodes is None:
        raise ValueError(f"Missing or incomplete evaluation: {output}")
    expected = EVALUATIONS[evaluation]
    if summary.get("planned_episodes") != expected or summary.get("executed_episodes") != expected or len(episodes) != expected:
        raise ValueError(f"Expected exactly {expected} episodes: {output}")
    if protocol.get("checkpoint_sha256") != run["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash does not match the frozen registry: {output}")
    if expected_summary_hash is not None and digest(output / "summary.json") != expected_summary_hash:
        raise ValueError(f"Summary was modified after runner completion: {output}")
    criterion = protocol.get("success_protocol", protocol)
    if (criterion.get("height_margin_m") != 0.04 or criterion.get("hold_steps") != 20
            or float(criterion.get("control_freq_hz", 0)) != 20 or criterion.get("horizon") != 400):
        raise ValueError(f"Success protocol mismatch or smoke-only run: {output}")
    if evaluation == "random200" and protocol.get("purpose") != "sealed_holdout":
        raise ValueError("Random final evaluation must use sealed_holdout states")
    if frozen_inputs is not None:
        required_hashes = frozen_inputs[evaluation]
        if any(protocol.get(key) != expected_hash for key, expected_hash in required_hashes.items()):
            raise ValueError(f"Dataset, split or random manifest differs from the frozen final protocol: {output}")
        if (protocol.get("execution_horizon") != 1
                or bool(protocol.get("temporal_ensemble")) != ("--temporal-ensemble" in run["policy_flags"])
                or float(protocol.get("temporal_coeff", 0)) != 0.01):
            raise ValueError(f"Policy execution differs from the frozen candidate: {output}")
    fingerprints = fingerprint_states(protocol)
    rows = {episode_id(row): row for row in episodes}
    if len(rows) != expected or set(rows) != set(fingerprints):
        raise ValueError(f"Episode IDs differ from frozen initial states: {output}")
    for row in rows.values():
        if row["status"] not in {"success", "timeout", "failure"}:
            raise ValueError(f"Unfinished or error episode in completed evaluation: {output}")
        step = row.get("completion_steps")
        if row["status"] == "success":
            if not isinstance(step, int) or not 20 <= step <= 400 or row["steps"] != step:
                raise ValueError("Successful completion-step count is invalid")
            if int(row.get("max_consecutive_success_steps", 0)) < 20:
                raise ValueError("A successful episode lacks the required 20-step hold")
        elif step is not None:
            raise ValueError("Unsuccessful episode incorrectly has completion_steps")
        elif int(row.get("max_consecutive_success_steps", 0)) >= 20:
            raise ValueError("Unsuccessful episode contradicts its recorded sustained-success streak")
        if row["status"] == "timeout" and row["steps"] != 400:
            raise ValueError("Timeout does not match the fixed horizon")
    success_rows = [r for r in rows.values() if r["status"] == "success"]
    rate = len(success_rows) / expected
    step_mean = statistics.mean([r["completion_steps"] for r in success_rows]) if success_rows else None
    if summary["successes"] != len(success_rows) or not math.isclose(float(summary["success_rate"]), rate, abs_tol=1e-10):
        raise ValueError("Summary success totals disagree with episode records")
    if (summary.get("timeouts") != sum(r["status"] == "timeout" for r in rows.values())
            or summary.get("failures") != sum(r["status"] == "failure" for r in rows.values())
            or summary.get("error_episodes", 0) != 0):
        raise ValueError("Summary timeout/failure totals disagree with episode records")
    reported_mean = summary.get("completion_steps_mean_success_only")
    if ((step_mean is None) != (reported_mean is None)
            or step_mean is not None and not math.isclose(step_mean, float(reported_mean), abs_tol=1e-8)):
        raise ValueError("Summary completion steps disagree with successful episodes")
    traces = trace_statistics(output / "trajectory.jsonl")
    metrics = {"method": run["method"], "demos": int(run["demos"]), "seed": int(run["seed"]),
               "evaluation": evaluation, "episodes": expected, "successes": len(success_rows),
               "success_rate": rate, "completion_steps_mean_success_only": step_mean,
               "timeouts": sum(r["status"] == "timeout" for r in rows.values()),
               "failures": sum(r["status"] == "failure" for r in rows.values()),
               "selected_step": run.get("step"), "roles": run.get("roles", []),
               "training_run": run.get("training_run"), "policy_flags": run.get("policy_flags", []),
               "checkpoint_sha256": run["checkpoint_sha256"], "output": str(output.relative_to(root)),
               "summary_sha256": digest(output / "summary.json"), "protocol_sha256": digest(output / "protocol.json"),
               "episodes_sha256": digest(output / "episodes.json"),
               "trajectory_sha256": digest(output / "trajectory.jsonl") if (output / "trajectory.jsonl").is_file() else None}
    detailed = []
    for identity, row in rows.items():
        trace = traces.get(identity)
        if trace:
            trace["complete"] = trace["trace_rows"] == int(row["steps"])
            if trace["complete"] and trace["max_streak"] != int(row.get("max_consecutive_success_steps", 0)):
                raise ValueError(f"Trajectory hold counts disagree with episode summary: {output}/{identity}")
        heights = [v for v in [trace["max_height"] if trace else None, row.get("max_cube_height_above_table_m")] if v is not None]
        detailed.append({"method": run["method"], "demos": run["demos"], "seed": run["seed"],
            "evaluation": evaluation, "initial_state_id": identity, "state_fingerprint": fingerprints[identity],
            "status": row["status"], "steps": row["steps"], "completion_steps": row.get("completion_steps"),
            "failure_reason": row.get("failure_reason"), "failure_category": failure_category(row, trace),
            "first_height_success_step": row.get("first_height_success_step"),
            "max_streak": max(trace["max_streak"] if trace else 0, int(row.get("max_consecutive_success_steps", 0))),
            "max_height": max(heights) if heights else None,
            "trace_source": ("trajectory" if trace["complete"] else "partial_trajectory_and_episode_summary") if trace else "episode_summary",
            "trace_rows": trace["trace_rows"] if trace else 0})
    return metrics, detailed, rows, fingerprints


def aggregate_seeds(metrics, seeds):
    groups = defaultdict(list)
    for row in metrics:
        groups[(row["method"], row["demos"], row["evaluation"])].append(row)
    result = []
    for (method, demos, evaluation), rows in sorted(groups.items()):
        actual_seeds = sorted(r["seed"] for r in rows)
        if actual_seeds != sorted(seeds):
            raise ValueError(f"Expected the five fresh seeds for {method}/{demos}/{evaluation}; got {actual_seeds}")
        spread = descriptives([r["success_rate"] for r in rows])
        steps = descriptives([r["completion_steps_mean_success_only"] for r in rows if r["completion_steps_mean_success_only"] is not None])
        result.append({"method": method, "demos": demos, "evaluation": evaluation, "seeds": actual_seeds,
            "n_training_seeds": len(rows), "fixed_initial_states_per_seed": EVALUATIONS[evaluation],
            **{"success_rate_" + k: v for k, v in spread.items() if k != "n"},
            "success_rate_range_width": spread["max"] - spread["min"],
            "success_only_step_mean_across_seed_means": steps["mean"],
            "success_only_step_std_across_seed_means": steps["std"],
            "seeds_with_at_least_one_success": steps["n"],
            "uncertainty": "sample standard deviation across training seeds; no pooled binomial CI"})
    return result


def paired_seed(a, b):
    """B minus A on identical seed + identical physical initial states."""
    ma, _, rows_a, fingerprints_a = a
    mb, _, rows_b, fingerprints_b = b
    if ma["seed"] != mb["seed"] or ma["evaluation"] != mb["evaluation"] or fingerprints_a != fingerprints_b:
        raise ValueError("Paired comparison requires the same seed and identical state/XML fingerprints")
    detailed, differences, counts = [], [], Counter()
    for identity in sorted(rows_a):
        ra, rb = rows_a[identity], rows_b[identity]
        sa, sb = ra["status"] == "success", rb["status"] == "success"
        category = "both_success" if sa and sb else "a_only_success" if sa else "b_only_success" if sb else "both_unsuccessful"
        counts[category] += 1
        step_difference = rb["completion_steps"] - ra["completion_steps"] if sa and sb else None
        if step_difference is not None:
            differences.append(step_difference)
        detailed.append({"method_a": ma["method"], "demos_a": ma["demos"], "method_b": mb["method"],
                        "demos_b": mb["demos"], "seed": ma["seed"], "evaluation": ma["evaluation"],
                        "initial_state_id": identity, "status_a": ra["status"], "status_b": rb["status"],
                        "success_difference_b_minus_a": int(sb) - int(sa),
                        "completion_steps_a": ra.get("completion_steps"), "completion_steps_b": rb.get("completion_steps"),
                        "completion_step_difference_b_minus_a_common_success_only": step_difference})
    result = {k: detailed[0][k] for k in ["method_a", "demos_a", "method_b", "demos_b", "seed", "evaluation"]}
    result.update(n_matched_initial_states=len(detailed),
                  success_difference_b_minus_a=statistics.mean(r["success_difference_b_minus_a"] for r in detailed),
                  mean_step_difference_b_minus_a_common_success_only=statistics.mean(differences) if differences else None,
                  shared_training_run=bool(ma.get("training_run") and ma.get("training_run") == mb.get("training_run")),
                  identical_checkpoint=bool(ma.get("checkpoint_sha256") and ma.get("checkpoint_sha256") == mb.get("checkpoint_sha256")),
                  policy_flags_a=ma.get("policy_flags", []), policy_flags_b=mb.get("policy_flags", []),
                  **{key: counts[key] for key in ["both_success", "a_only_success", "b_only_success", "both_unsuccessful"]})
    return result, detailed


def build_pairs(loaded, seeds):
    by_eval_seed = defaultdict(list)
    for item in loaded:
        by_eval_seed[(item[0]["evaluation"], item[0]["seed"])].append(item)
    per_seed, episode_rows = [], []
    for _, members in sorted(by_eval_seed.items()):
        for a, b in itertools.combinations(sorted(members, key=lambda x: (x[0]["method"], x[0]["demos"])), 2):
            ma, mb = a[0], b[0]
            same_method_size_effect = ma["method"] == mb["method"] and ma["demos"] != mb["demos"]
            same_size_method_effect = ma["demos"] == mb["demos"] and ma["method"] != mb["method"]
            if not (same_method_size_effect or same_size_method_effect):
                continue
            row, detail = paired_seed(a, b)
            per_seed.append(row)
            episode_rows.extend(detail)
    groups = defaultdict(list)
    for row in per_seed:
        groups[tuple(row[k] for k in ["method_a", "demos_a", "method_b", "demos_b", "evaluation"])].append(row)
    aggregate = []
    for key, rows in sorted(groups.items()):
        if sorted(r["seed"] for r in rows) != sorted(seeds):
            raise ValueError("A paired comparison is missing a fresh training seed")
        result = dict(zip(["method_a", "demos_a", "method_b", "demos_b", "evaluation"], key))
        for prefix, values in [
            ("paired_success_delta", [r["success_difference_b_minus_a"] for r in rows]),
            ("paired_common_success_step_delta", [r["mean_step_difference_b_minus_a_common_success_only"] for r in rows if r["mean_step_difference_b_minus_a_common_success_only"] is not None])]:
            result.update({prefix + "_" + k: value for k, value in descriptives(values).items()})
        result["seeds"] = sorted(r["seed"] for r in rows)
        result["seed_pairs_sharing_training_run"] = sum(r["shared_training_run"] for r in rows)
        result["seed_pairs_with_identical_checkpoint"] = sum(r["identical_checkpoint"] for r in rows)
        result["direction"] = "B minus A; negative step difference means B is faster on jointly successful states"
        aggregate.append(result)
    return per_seed, episode_rows, aggregate


def display_method(name):
    return {"baseline": "Baseline", "low_lr": "Low learning rate", "shift4": "Shift augmentation",
            "chunk10": "Chunk length 10", "kl1": "KL weight 1", "baseline_temporal": "Temporal ensemble"}.get(name, name.replace("_", " "))


def load_training_process(root, campaign, runner_status):
    """Read frozen training and development selection evidence only after final completion."""
    recipes = ["baseline", "low_lr", "shift4", "chunk10", "kl1"]
    expected_changes = {"baseline": set(), "low_lr": {"lr", "lr_backbone"},
                        "shift4": {"image_shift_pixels"}, "chunk10": {"chunk_size"}, "kl1": {"kl_weight"}}
    factors = {"baseline": "基线", "low_lr": "主干及非主干学习率同比降低", "shift4": "图像平移增强",
               "chunk10": "预测动作块长度", "kl1": "KL 损失权重"}
    if set(campaign["configs"]) != set(recipes) or len(campaign["candidates"]) != 6:
        raise ValueError("Expected five unique training recipes and six screening candidates")
    configs, recipe_rows = {}, []
    for recipe in recipes:
        path = resolve(root, campaign["configs"][recipe])
        if digest(path) != campaign["config_sha256"][recipe]:
            raise ValueError(f"Frozen recipe config changed: {recipe}")
        configs[recipe] = read_json(path)
        actual = read_json(root / f"optimization/screen/{recipe}/config.json")
        expected = dict(configs[recipe], seed=campaign["screen_seed"], train_split="train_50")
        if actual != expected:
            raise ValueError(f"Actual screening training config differs from the frozen recipe: {recipe}")
    baseline = configs["baseline"]
    for recipe in recipes:
        config = configs[recipe]
        changes = {key: {"baseline": baseline.get(key, "not_explicitly_set"), "candidate": config.get(key, "not_explicitly_set")}
                   for key in set(baseline) | set(config) if key != "name" and baseline.get(key) != config.get(key)}
        if set(changes) != expected_changes[recipe]:
            raise ValueError(f"Recipe is no longer the declared single-factor experiment: {recipe}/{sorted(changes)}")
        recipe_rows.append({"recipe": recipe, "factor": factors[recipe], "differences_from_baseline": changes,
                           "config_file": campaign["configs"][recipe], "config_sha256": campaign["config_sha256"][recipe]})
    checkpoint_rule = ["maximum_valid_successes", "minimum_mean_success_steps", "earliest_step"]
    candidate_rule = ["maximum_min_valid_dev_success_rate", "maximum_sum_valid_dev_success_rate",
                      "minimum_mean_of_valid_dev_success_step_means", "lexicographic_name"]
    if campaign["checkpoint_selection"] != checkpoint_rule or campaign["candidate_selection"] != candidate_rule:
        raise ValueError("Unknown selection rule; do not silently describe it as the previous protocol")
    selection_path = root / "optimization/selection.json"
    selection = read_json(selection_path)
    if (runner_status.get("stages", {}).get("screen", {}).get("status") != "complete"
            or digest(selection_path) != runner_status["stages"]["screen"]["selection_sha256"]
            or selection["campaign_sha256"] != digest(root / "optimization/campaign.json")
            or selection.get("final_data_used") is not False or selection["ranking_rule"] != candidate_rule):
        raise ValueError("Screening selection lacks matching frozen, pre-test provenance")
    candidates = {r["name"]: r for r in campaign["candidates"]}
    ranking = selection["ranking"]
    if len(ranking) != 6 or {r["candidate"] for r in ranking} != set(candidates):
        raise ValueError("Screening ranking does not contain exactly the six frozen candidates")
    def completion(summary):
        return float(summary["completion_steps_mean_success_only"]) if summary["successes"] else float("inf")
    def rank_key(row):
        valid, dev = row["chosen"]["valid_summary"], row["dev_summary"]
        return (-min(valid["success_rate"], dev["success_rate"]), -(valid["success_rate"] + dev["success_rate"]),
                (completion(valid) + completion(dev)) / 2, row["candidate"])
    screen_rows = []
    for rank, entry in enumerate(ranking, 1):
        candidate = candidates[entry["candidate"]]
        per_candidate_path = root / f"optimization/selections/screen_{entry['candidate']}.json"
        per_candidate = read_json(per_candidate_path)
        if (entry["recipe"] != candidate["recipe"] or entry["policy_flags"] != candidate["policy_flags"]
                or any(entry[key] != per_candidate[key] for key in ["candidate", "recipe", "policy_flags", "chosen", "milestones"])):
            raise ValueError("Candidate selection file disagrees with the frozen screening ranking")
        if sorted(m["step"] for m in entry["milestones"]) != sorted(campaign["milestones"]):
            raise ValueError("Candidate selection does not cover the frozen checkpoint milestones")
        chosen = min(entry["milestones"], key=lambda m: (-m["valid_summary"]["successes"], completion(m["valid_summary"]), m["step"]))
        if chosen != entry["chosen"]:
            raise ValueError("Chosen checkpoint contradicts the frozen validation ranking rule")
        summaries = {"valid": chosen["valid_summary"], "dev": entry["dev_summary"]}
        for split, summary in summaries.items():
            relative = chosen["valid_output"] if split == "valid" else entry["dev_output"]
            expected_hash = chosen["valid_summary_sha256"] if split == "valid" else entry["dev_summary_sha256"]
            path = resolve(root, relative) / "summary.json"
            if digest(path) != expected_hash or read_json(path) != summary:
                raise ValueError("Screening valid/dev summary differs from the saved selection evidence")
            n = summary.get("executed_episodes")
            if (not summary.get("complete") or n != 20 or summary.get("planned_episodes") != 20
                    or summary.get("error_episodes", 0) or not 0 <= summary["successes"] <= n
                    or not math.isclose(summary["success_rate"], summary["successes"] / n, abs_tol=1e-10)):
                raise ValueError("Invalid or incomplete development screening summary")
            mean = summary.get("completion_steps_mean_success_only")
            if (summary["successes"] == 0 and mean is not None
                    or summary["successes"] > 0 and (mean is None or not math.isfinite(float(mean)) or not 20 <= mean <= 400)):
                raise ValueError("Invalid screening successful-episode step mean")
        valid, dev = summaries["valid"], summaries["dev"]
        screen_rows.append({"rank": rank, "candidate": entry["candidate"], "recipe": entry["recipe"],
            "screen_seed": campaign["screen_seed"], "train_demos": 50, "selected_step": chosen["step"],
            "valid_successes": valid["successes"], "valid_episodes": 20, "valid_success_rate": valid["success_rate"],
            "valid_success_only_mean_steps": valid["completion_steps_mean_success_only"],
            "dev_successes": dev["successes"], "dev_episodes": 20, "dev_success_rate": dev["success_rate"],
            "dev_success_only_mean_steps": dev["completion_steps_mean_success_only"],
            "is_winner": entry["candidate"] == selection["winner"]["candidate"],
            "policy_flags": entry["policy_flags"], "checkpoint_sha256": chosen["checkpoint_sha256"],
            "candidate_selection_sha256": digest(per_candidate_path)})
    if ranking != sorted(ranking, key=rank_key) or selection["winner"] != ranking[0]:
        raise ValueError("Screening winner/ranking contradicts its frozen decision rule")
    v1 = []
    for relative in ["runs/lift20_seed42/config.json", "runs/lift50_seed42/config.json"]:
        path = root / relative
        if path.is_file():
            config = read_json(path)
            v1.append({"source": relative, "source_sha256": digest(path), "steps": config.get("steps"),
                       "train_split": config.get("train_split"), "checkpoint_selection": config.get("checkpoint_selection")})
    if not v1 and (root / "configs/lift_act.json").is_file():
        path = root / "configs/lift_act.json"
        config = read_json(path)
        v1.append({"source": "configs/lift_act.json", "source_sha256": digest(path), "steps": config.get("steps"),
                   "train_split": "original config only; no run record included", "checkpoint_selection": config.get("checkpoint_selection")})
    labels = {"state_dim": "状态维度", "action_dim": "动作维度", "camera_names": "相机", "image_size": "图像边长",
        "backbone": "视觉主干", "pretrained_backbone": "预训练主干", "hidden_dim": "隐藏维度", "dim_feedforward": "前馈维度",
        "enc_layers": "编码层数", "dec_layers": "解码层数", "nheads": "注意力头数", "chunk_size": "动作块长度（基线）",
        "kl_weight": "KL 权重（基线）", "lr": "主学习率（基线）", "lr_backbone": "主干学习率（基线）",
        "batch_size": "批大小", "steps": "每次训练迭代上限", "eval_every": "离线验证间隔", "weight_decay": "权重衰减",
        "grad_clip": "梯度裁剪", "dropout": "Dropout", "amp_dtype": "混合精度类型", "deterministic": "确定性选项"}
    hyperparameters = [{"parameter": key, "label": label, "value": baseline[key]} for key, label in labels.items() if key in baseline]
    return {"campaign_sha256": digest(root / "optimization/campaign.json"), "screen_selection_sha256": digest(selection_path),
            "screen_seed": campaign["screen_seed"], "milestones": campaign["milestones"],
            "baseline_config": baseline, "hyperparameters": hyperparameters, "recipe_comparison": recipe_rows,
            "screening_candidates": screen_rows, "winner": selection["winner"]["candidate"],
            "checkpoint_rule": checkpoint_rule, "candidate_rule": candidate_rule, "v1_config_evidence": v1}


def training_process_markdown(process, output):
    lines = ["## 任务 3：训练流程与筛选依据", "",
        "以下超参、候选差异和筛选数值来自冻结 campaign、实际训练配置及筛选文件，并已核验哈希。五个独立训练 recipe 使用相同的 50 条示范和筛选种子；时间集成复用基线权重，构成第六个推理候选。", "",
        "| 冻结参数 | 值 |", "|---|---|"]
    def value(v):
        return json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict, bool)) else str(v)
    for row in process["hyperparameters"]:
        lines.append(f"| {row['label']} | {value(row['value'])} |")
    lines += ["", f"筛选种子为 {process['screen_seed']}；闭环 checkpoint 固定在训练步 {', '.join(map(str, process['milestones']))}。", "",
              "| 训练 recipe | 单因素变化 | 相对 baseline 的实际配置差异 |", "|---|---|---|"]
    for row in process["recipe_comparison"]:
        changes = "; ".join(f"{key}: {value(change['baseline'])} → {value(change['candidate'])}" for key, change in sorted(row["differences_from_baseline"].items())) or "无"
        lines.append(f"| {row['recipe']} | {row['factor']} | {changes} |")
    lines += ["", "`not_explicitly_set` 表示基线配置未显式设置该项；本轮 image_shift_pixels 在训练器中的默认值是 0。低学习率方案同时同比调整主学习率与主干学习率，表中保留两项改动，不将它们隐去。", "",
        "每个候选先在固定 valid20 上选择 checkpoint：成功回合数最多者优先；并列时仅成功回合平均步数更小者优先；再并列时选择更早的训练步。", "",
        "候选 winner 使用预先冻结的排序：先最大化 valid20 与开发随机 dev20 成功率的较小值；再最大化两者成功率之和；再最小化两个成功回合平均步数的均值；最后按候选名称字典序打破平局。零成功场景的完成步数在排序时按无穷大处理，报告仍保留为空值。", "",
        "| 排名 | 候选 | 选中训练步 | valid 成功数/20 | valid 成功率 | valid 成功步数 | dev 成功数/20 | dev 成功率 | dev 成功步数 |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in process["screening_candidates"]:
        lines.append(f"| {row['rank']} | {row['candidate']} | {row['selected_step']} | {row['valid_successes']}/20 | {number(row['valid_success_rate'], True)} | {number(row['valid_success_only_mean_steps'])} | {row['dev_successes']}/20 | {number(row['dev_success_rate'], True)} | {number(row['dev_success_only_mean_steps'])} |")
    lines += ["", f"按上述开发数据规则入选的候选为 `{process['winner']}`。该结论来自筛选文件，未用封存测试集重新选 winner。全部六个候选都保留；完整表见 `screening_candidates.csv`。", "",
              "### 第一轮与第二轮的 checkpoint 口径", ""]
    if process["v1_config_evidence"]:
        rules = sorted({str(row["checkpoint_selection"]) for row in process["v1_config_evidence"]})
        lines += ["第一轮配置记录的选模规则为：" + "；".join(f"`{rule}`" for rule in rules) + "。对应配置来源与哈希保存在 `training_process.json`。", ""]
    else:
        lines += ["当前交付目录未包含第一轮选模配置，无法从本次文件重新核验第一轮规则；不补写缺失证据。", ""]
    lines += [f"第二轮训练器仍按 `{process['baseline_config'].get('checkpoint_selection', '未登记')}` 维护 `best.pt`，便于检查离线拟合；正式复验与交接使用 runner 在固定里程碑中按闭环 valid20 选出的 `chosen` checkpoint。它不必等于离线 L1 最小的 `best.pt`。", "",
              "### 训练曲线与离线—闭环对照", "",
              "训练 L1、验证 z=0 动作块 L1 和第一动作 L1 的定义不同；它们不能直接换算为闭环成功率。20/50/100 条示范分别计算训练集归一化统计量，也不能把各组归一化 L1 的高低当成数据量优劣结论。", ""]
    curve_dir = output / "training_curves"
    curve_status = read_json(curve_dir / "status.json", {})
    if curve_status.get("ready"):
        notes = curve_dir / "README_zh.md"
        if notes.is_file():
            lines += ["[训练曲线说明与数据来源](training_curves/README_zh.md)", ""]
        for stem in curve_status.get("figures", []):
            png, pdf = curve_dir / (stem + ".png"), curve_dir / (stem + ".pdf")
            if png.is_file() and pdf.is_file():
                lines += [f"[{stem}（PDF）](training_curves/{stem}.pdf)", "", f"![{stem}](training_curves/{stem}.png)", ""]
    else:
        lines += ["训练曲线尚未在本报告目录生成。运行 `python scripts/plot_optimization_training.py --stage all` 后重新运行汇总脚本，报告会链接真实图表；此处不插入占位曲线。", ""]
    return lines


def make_figures(output, metrics, aggregates, pair_rows, pair_aggregates):
    # Figure contract: quantify repeatability and matched improvement; each point
    # is a fresh training seed, and each seed reuses the same frozen initial states.
    # Quantitative grid; 183-mm width; 8-pt floor; English labels; PNG/PDF exports.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 10, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})
    def export(fig, stem):
        fig.savefig(output / f"{stem}.png", dpi=600)
        fig.savefig(output / f"{stem}.pdf")
        fig.savefig(output / f"{stem}.svg")
    figures = []
    for evaluation, title in [("newholdout60", "Held-out demonstration initial states (60)"), ("random200", "Frozen random initial states (200)")]:
        groups = [g for g in aggregates if g["evaluation"] == evaluation]
        if not groups:
            continue
        fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
        upper = 100.0
        labels = []
        for index, group in enumerate(groups):
            values = sorted([m for m in metrics if (m["method"], m["demos"], m["evaluation"]) == (group["method"], group["demos"], evaluation)], key=lambda r: r["seed"])
            color = "#777777" if group["method"] == "baseline" else "#4878A8"
            rates = [r["success_rate"] * 100 for r in values]
            ax.scatter(index + np.linspace(-0.12, 0.12, len(values)), rates, s=25, color=color, zorder=3)
            mean, std = 100 * group["success_rate_mean"], 100 * (group["success_rate_std"] or 0)
            ax.errorbar(index, mean, yerr=std, fmt="D", markersize=4, capsize=4, color="#222222", linewidth=1.1, zorder=4)
            upper = max(upper, mean + std)
            labels.append(f"{display_method(group['method'])}\n{group['demos']} demonstrations")
        ax.set_xticks(range(len(groups)), labels)
        ax.set_ylim(min(0.0, min(100 * (g["success_rate_mean"] - (g["success_rate_std"] or 0)) for g in groups) - 2), upper + 5)
        ax.set_ylabel("Sustained success rate (%)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.18)
        fig.supxlabel("Dots: five training seeds; diamonds and bars: mean ± sample SD", fontsize=8)
        stem = f"success_rates_{evaluation}"
        export(fig, stem)
        plt.close(fig)
        figures.append(stem)
        pairs = [g for g in pair_aggregates if g["evaluation"] == evaluation]
        for field, prefix, xlabel in [
            ("success_difference_b_minus_a", "paired_success_delta", "Success-rate difference, B − A (percentage points)"),
            ("mean_step_difference_b_minus_a_common_success_only", "paired_common_success_step_delta", "Completion-step difference, B − A (joint successes only)")]:
            if not pairs:
                continue
            fig, ax = plt.subplots(figsize=(7.2, max(3.0, 1.2 + len(pairs) * 0.58)), layout="constrained")
            labels = []
            for index, group in enumerate(pairs):
                values = [r[field] for r in pair_rows if all(r[k] == group[k] for k in ["method_a", "demos_a", "method_b", "demos_b", "evaluation"]) and r[field] is not None]
                scale = 100 if prefix == "paired_success_delta" else 1
                if values:
                    ax.scatter(np.asarray(values) * scale, index + np.linspace(-0.11, 0.11, len(values)), s=24, color="#4878A8", zorder=3)
                    ax.errorbar(group[prefix + "_mean"] * scale, index, xerr=(group[prefix + "_std"] or 0) * scale,
                                fmt="D", markersize=4, capsize=4, color="#222222", zorder=4)
                else:
                    ax.text(0, index, "No jointly successful states", ha="left", va="center", fontsize=8)
                labels.append(f"{display_method(group['method_b'])} {group['demos_b']} −\n{display_method(group['method_a'])} {group['demos_a']}")
            ax.axvline(0, color="#999999", linewidth=0.8)
            ax.set_yticks(range(len(pairs)), labels)
            ax.set_ylim(-0.5, len(pairs) - 0.5)
            ax.set_xlabel(xlabel)
            ax.set_title(title)
            ax.grid(axis="x", alpha=0.18)
            fig.supxlabel("One point per matched training seed; mean ± sample SD; no pooled confidence interval", fontsize=8)
            stem = f"{prefix}_{evaluation}"
            export(fig, stem)
            plt.close(fig)
            figures.append(stem)
    return figures


def number(value, percent=False):
    if value is None:
        return "无可用值"
    return f"{value * 100:.2f}%" if percent else f"{value:.2f}"


def write_report(output, registry, aggregates, paired, failures, jobs, figures, training_process):
    unique_training_runs = len({r["training_run"] for r in registry["runs"]})
    shared_role_models = sum(set(r.get("roles", [])) >= {"winner", "baseline_control"} for r in registry["runs"])
    lines = ["# ACT Lift 优化实验报告（第二轮）", "",
        "本报告汇总配置冻结后的复验结果。筛选使用 seed 42；正式复验使用 11、22、33、44、55 五个新训练种子。新增 60 个示范初态与 200 个随机初态分别报告。", "",
        "成功要求方块中心高于桌面 4 cm，连续保持 20 个控制步；控制频率 20 Hz，回合上限 400 步。完成步数计入保持阶段，只统计成功回合。没有成功回合时记为空值，不记为 0。", "",
        f"本轮注册 {len(registry['runs'])} 个方法/示范数/种子组合，来自 {unique_training_runs} 个独立训练运行；其中 {shared_role_models} 个模型同时承担入选方案与基线对照角色，按同一个模型计数。若基线与时间集成共享训练，它们仍是不同推理设置，不是新增独立训练种子。每组始终以五个训练种子汇总。", "",
        "新增示范初态集报告 20、50、100 条训练示范的结果；200 个随机初态仅评测 50 条示范组。未安排的随机 20/100 条示范实验不填为零，也不从其他组外推。模型配置、共享训练路径、权重哈希和推理参数见 `model_registry.csv`。", ""]
    lines += training_process_markdown(training_process, output)
    lines += [
        "## 跨训练种子结果", "",
        "表中均值和标准差以训练种子为统计单位，标准差使用样本标准差。每个种子重复使用同一组初态；不将 5×60 或 5×200 次执行当作互相独立的新初态，也不据此计算二项分布窄置信区间。", "",
        "| 评测集 | 方法 | 示范数 | 种子数 | 成功率均值 ± SD | 种子间范围 | 成功回合步数均值* |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in aggregates:
        lines.append(f"| {row['evaluation']} | {row['method']} | {row['demos']} | {row['n_training_seeds']} | {number(row['success_rate_mean'], True)} ± {number(row['success_rate_std'], True)} | {number(row['success_rate_min'], True)}–{number(row['success_rate_max'], True)} | {number(row['success_only_step_mean_across_seed_means'])} |")
    lines += ["", "*先计算每个种子成功回合的平均步数，再对有成功回合的种子求均值。该列对应的成功回合集合可能不同，不能单独据此判断方法更快。逐种子数值及实际成功数保存在 `seed_metrics.csv`。", "",
              "## 同初态配对比较", "",
              "每个比较固定训练种子，并逐个核对初态的状态与 XML 哈希。成功差使用全部共同初态；完成步数差只使用两方法都成功的回合。正成功差表示 B 成功率更高，负步数差表示 B 在共同成功集上更快。这些是描述性比较，不宣称统计显著。", "",
              "| 评测集 | A → B | 示范数 A → B | 成功率差均值 ± SD（百分点） | 共同成功步数差均值 ± SD | 有共同成功的种子数 |", "|---|---|---|---:|---:|---:|"]
    for row in paired:
        lines.append(f"| {row['evaluation']} | {row['method_a']} → {row['method_b']} | {row['demos_a']} → {row['demos_b']} | {number(row['paired_success_delta_mean'] * 100)} ± {number(row['paired_success_delta_std'] * 100 if row['paired_success_delta_std'] is not None else None)} | {number(row['paired_common_success_step_delta_mean'])} ± {number(row['paired_common_success_step_delta_std'])} | {row['paired_common_success_step_delta_n']} |")
    lines += ["", "`paired_seed_metrics.csv` 保留每个种子的两者均成功、仅 A 成功、仅 B 成功及两者均未成功数量；`paired_episodes.csv` 保留全部配对记录。步数差跨种子的平均只包含存在共同成功回合的种子，具体数量见表。", "",
              "配对表另记录是否共享训练运行及是否为相同 checkpoint。若两个推理方法各自选择了不同 checkpoint，差异包含验证集选模的影响，不能解释成只改变推理方式的纯消融。", "",
              "## 失败与运行记录", "",
              "失败分类依据逐步高度与连续保持计数：从未越过 4 cm；曾越过但未保持满 20 步；数值或策略异常；提前终止或其他失败。若轨迹缺失则明确使用回合摘要，不能把缺失轨迹推断为从未举起。全部成功、超时和失败均保留在 `episodes_all.csv`，原始原因保留不改。", "",
              "| 评测集 | 方法 | 示范数 | 分类 | 每种子回合数均值 | 每种子占比均值 |", "|---|---|---:|---|---:|---:|"]
    for row in failures:
        if row["category"] != "sustained_success":
            lines.append(f"| {row['evaluation']} | {row['method']} | {row['demos']} | {row['category']} | {number(row['mean_count_per_seed'])} | {number(row['mean_fraction_per_seed'], True)} |")
    failed_jobs = [j for j in jobs if j["status"] in {"failed", "interrupted"}]
    retried_jobs = [j for j in jobs if j["attempt_count"] > 1]
    lines += ["", f"运行登记表包含 {len(jobs)} 个训练或评测作业，其中当前状态为失败或中断的有 {len(failed_jobs)} 个，包含多次运行尝试的有 {len(retried_jobs)} 个。当前完成状态不代表历史上从未中断；各次尝试的日志、恢复命令和结束记录见 `job_attempts.csv`。所有作业保存在 `jobs.csv`，不删除不理想的尝试。", "",
              "## 图表与可复核材料", "",
              "图中每个点是一项训练种子的结果，菱形和误差棒表示均值 ± 样本标准差。图表不是置信区间。原始数据和输入文件 SHA256 见 CSV 与 `analysis.json`。", ""]
    for stem in figures:
        lines += [f"![{stem}]({stem}.png)", ""]
    lines += ["## 解释边界", "",
              "训练种子重复检验训练随机性，固定初态检验该初态集合上的表现；两者都不能替代跨任务或不同分布的泛化验证。随机初态仍采用本项目 Lift 环境分布。100 条示范属于独立的数据量扩展，不能写成 50 条示范的结果。", "",
              "筛选和 checkpoint 选择须使用验证集与开发随机初态。正式测试结果用于报告；部署权重应保持测试前冻结的选择，不根据此表重新挑选最好种子。第一轮报告与实验记录保留，本报告不替换其历史结果。", ""]
    (output / "second_round_report_zh.md").write_text("\n".join(lines), encoding="utf-8")


def job_tables(status):
    jobs, attempts = [], []
    for name, row in status.get("jobs", {}).items():
        jobs.append({"job_id": name, "kind": row.get("specification", {}).get("kind"),
                     "status": row.get("status"), "output": row.get("output"), "error": row.get("error"),
                     "attempt_count": len(row.get("attempts", [])), "adopted_precompleted": row.get("adopted_precompleted", False)})
        for attempt in row.get("attempts", []):
            attempts.append(dict(job_id=name, **attempt))
    return jobs, attempts


def self_test():
    # Synthetic records are confined to executable tests, never exported as results.
    assert descriptives([])["mean"] is None
    assert descriptives([0.5])["std"] is None
    assert math.isclose(descriptives([0, 1])["std"], math.sqrt(0.5))
    assert failure_category({"status": "timeout", "max_cube_height_above_table_m": 0.03}) == "never_crossed_height_threshold"
    assert failure_category({"status": "timeout", "max_cube_height_above_table_m": 0.08}) == "transient_lift_no_hold"
    assert failure_category({"status": "timeout"}) == "unclassified_missing_trace"
    def row(success, steps):
        return {"status": "success" if success else "timeout", "completion_steps": steps if success else None}
    ra = {"i0": row(True, 30), "i1": row(False, None), "i2": row(True, 40)}
    rb = {"i0": row(True, 25), "i1": row(True, 70), "i2": row(False, None)}
    a = ({"method": "baseline", "demos": 50, "seed": 11, "evaluation": "newholdout60"}, [], ra, {k: k for k in ra})
    b = ({"method": "shift4", "demos": 50, "seed": 11, "evaluation": "newholdout60"}, [], rb, {k: k for k in rb})
    pair, detailed = paired_seed(a, b)
    assert pair["success_difference_b_minus_a"] == 0
    assert pair["mean_step_difference_b_minus_a_common_success_only"] == -5
    assert pair["both_success"] == pair["a_only_success"] == pair["b_only_success"] == 1
    assert detailed[1]["completion_step_difference_b_minus_a_common_success_only"] is None
    aggregates = aggregate_seeds([{"method": "baseline", "demos": 50, "evaluation": "newholdout60", "seed": seed,
        "success_rate": rate, "completion_steps_mean_success_only": 30} for seed, rate in zip(EXPECTED_SEEDS, [0, .25, .5, .75, 1])], EXPECTED_SEEDS)
    assert aggregates[0]["n_training_seeds"] == 5 and aggregates[0]["success_rate_mean"] == .5
    assert aggregates[0]["fixed_initial_states_per_seed"] == 60
    assert math.isclose(aggregates[0]["success_rate_std"], statistics.stdev([0, .25, .5, .75, 1]))
    bad = (dict(b[0], seed=22), [], rb, b[3])
    try:
        paired_seed(a, bad)
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched seeds were paired")
    try:
        paired_seed(a, (b[0], [], rb, dict(b[3], i0="modified")))
    except ValueError:
        pass
    else:
        raise AssertionError("Different physical states were paired")
    print("PASS: sample-SD, empty-success handling, failure categories, matched-state/seed pairing, joint-success-only steps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, help="Default: <root>/optimization/report")
    parser.add_argument("--status-only", action="store_true", help="Never open sealed evaluation outcomes")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / "optimization/report"
    output.mkdir(parents=True, exist_ok=True)
    campaign_dir = root / "optimization"
    registry = read_json(campaign_dir / "run_registry.json", {})
    plan = read_json(campaign_dir / "replicate_plan.json", {})
    runner_status = read_json(campaign_dir / "status.json", {})
    campaign = read_json(campaign_dir / "campaign.json", {})
    status_rows = build_status(root, plan, registry, runner_status)
    jobs, attempts = job_tables(runner_status)
    csv_write(output / "experiment_status.csv", status_rows)
    csv_write(output / "jobs.csv", jobs)
    csv_write(output / "job_attempts.csv", attempts)
    registry_complete = registry.get("complete") is True
    final_stage_complete = runner_status.get("stages", {}).get("final", {}).get("status") == "complete"
    complete = registry_complete and final_stage_complete
    report_status = {"generated_utc": datetime.now(timezone.utc).isoformat(), "registry_complete": registry_complete,
        "runner_final_stage_complete": final_stage_complete,
        "explicit_status_only": args.status_only, "current_stage": runner_status.get("current_stage"),
        "active_job": runner_status.get("active_job"), "planned_evaluations": len(status_rows),
        "registered_evaluations": sum(r["registered"] for r in status_rows),
        "sealed_outcomes_opened": False, "metric_claims_available": False}
    json_write(output / "report_status.json", report_status)
    if args.status_only or not complete:
        json_write(output / "report_status.json", report_status)
        lines = ["# 第二轮优化进展", "", "正式汇总尚未完成；本次只读取运行状态和预期清单，没有打开封存评测结果。",
                 "", f"当前阶段：{runner_status.get('current_stage', '尚未登记')}。活动作业：{runner_status.get('active_job') or '无'}。",
                 f"已登记的计划评测项：{len(status_rows)}；其中已进入结果注册表：{report_status['registered_evaluations']}。",
                 "", "缺失、失败、中断和待执行项见 `experiment_status.csv`；全部作业与尝试见 `jobs.csv`、`job_attempts.csv`。",
                 "未完成数据不填为 0，不生成成功率图，不计算五种子均值。完整结束后重新运行本脚本。", ""]
        (output / "progress_zh.md").write_text("\n".join(lines), encoding="utf-8")
        print(json.dumps(report_status, indent=2, ensure_ascii=False))
        return
    final_protocol_path = campaign_dir / "final_protocol.json"
    selection_path = campaign_dir / "replicate_selection.json"
    final_results_path = campaign_dir / "final_results.json"
    final_protocol = read_json(final_protocol_path)
    selection = read_json(selection_path)
    final_results = read_json(final_results_path)
    if not final_protocol or not selection or not final_results or not plan:
        raise ValueError("Complete stage is missing a frozen plan, selection, protocol or final-results record")
    hash_checks = [
        (registry.get("final_protocol_sha256"), digest(final_protocol_path), "registry/final protocol"),
        (final_results.get("final_protocol_sha256"), digest(final_protocol_path), "results/final protocol"),
        (final_protocol.get("replicate_selection_sha256"), digest(selection_path), "final protocol/selection"),
        (selection.get("replicate_plan_sha256"), digest(campaign_dir / "replicate_plan.json"), "selection/replication plan"),
        (runner_status["stages"]["final"].get("results_sha256"), digest(final_results_path), "runner/final results"),
    ]
    if any(expected != actual for expected, actual, _ in hash_checks):
        raise ValueError("Frozen metadata hash mismatch: " + ", ".join(name for expected, actual, name in hash_checks if expected != actual))
    result_records = validate_registry(registry, plan, selection, final_protocol, final_results)
    training_process = load_training_process(root, campaign, runner_status)
    frozen_hashes = final_protocol["input_sha256"]
    frozen_inputs = {
        "newholdout60": {"dataset_sha256": frozen_hashes[campaign["final_dataset"]],
                         "split_sha256": frozen_hashes[campaign["final_split"]]},
        "random200": {"manifest_sha256": frozen_hashes[campaign["random_holdout"]]},
    }
    seeds = campaign.get("replicate_seeds", EXPECTED_SEEDS)
    if sorted(seeds) != EXPECTED_SEEDS or any(int(r["seed"]) == 42 for r in registry.get("runs", [])):
        raise ValueError("Final registry must contain only fresh seeds 11,22,33,44,55; screening seed 42 is separate")
    expected_keys = {model_key(row) for row in expected_models(plan, registry)}
    actual_keys = {model_key(row) for row in registry.get("runs", [])}
    if not actual_keys or actual_keys != expected_keys:
        raise ValueError("Complete registry differs from the frozen replication plan")
    loaded, errors = [], []
    for run in registry["runs"]:
        for evaluation in EVALUATIONS:
            if evaluation == "random200" and int(run["demos"]) != 50:
                continue
            try:
                label = "holdout60" if evaluation == "newholdout60" else evaluation
                expected_hash = result_records[model_key(run)][label]["summary_sha256"]
                loaded.append(load_evaluation(root, run, evaluation, frozen_inputs, expected_hash))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                errors.append({"method": run["method"], "demos": run["demos"], "seed": run["seed"],
                               "evaluation": evaluation, "error": repr(exc)})
    report_status["sealed_outcomes_opened"] = True
    if errors:
        report_status["validation_errors"] = errors
        json_write(output / "report_status.json", report_status)
        csv_write(output / "validation_errors.csv", errors)
        raise ValueError("Final results failed validation; see report/validation_errors.csv. No aggregate claims generated.")
    # Every method and every seed in one evaluation must use exactly the same states.
    for evaluation in EVALUATIONS:
        members = [r for r in loaded if r[0]["evaluation"] == evaluation]
        if members and any(row[3] != members[0][3] for row in members[1:]):
            raise ValueError(f"Initial-state sets vary across runs: {evaluation}")
    metrics = [item[0] for item in loaded]
    episodes = [row for item in loaded for row in item[1]]
    aggregates = aggregate_seeds(metrics, seeds)
    pair_rows, pair_episodes, pair_aggregates = build_pairs(loaded, seeds)
    failure_rows = []
    for group in aggregates:
        group_eps = [r for r in episodes if all(r[k] == group[k] for k in ["method", "demos", "evaluation"])]
        for category in sorted({r["failure_category"] for r in group_eps}):
            counts = [sum(r["seed"] == seed and r["failure_category"] == category for r in group_eps) for seed in seeds]
            failure_rows.append({"method": group["method"], "demos": group["demos"], "evaluation": group["evaluation"],
                "category": category, "seeds": seeds, "counts_per_seed": counts,
                "mean_count_per_seed": statistics.mean(counts),
                "mean_fraction_per_seed": statistics.mean(counts) / EVALUATIONS[group["evaluation"]]})
    for name, rows in [("seed_metrics", metrics), ("aggregate_metrics", aggregates), ("episodes_all", episodes),
                       ("paired_seed_metrics", pair_rows), ("paired_episodes", pair_episodes),
                       ("paired_aggregate_metrics", pair_aggregates), ("failure_profiles", failure_rows)]:
        csv_write(output / (name + ".csv"), rows)
    csv_write(output / "model_registry.csv", registry["runs"])
    csv_write(output / "frozen_hyperparameters.csv", training_process["hyperparameters"])
    csv_write(output / "recipe_comparison.csv", training_process["recipe_comparison"])
    csv_write(output / "screening_candidates.csv", training_process["screening_candidates"])
    json_write(output / "training_process.json", training_process)
    figures = [] if args.no_figures else make_figures(output, metrics, aggregates, pair_rows, pair_aggregates)
    write_report(output, registry, aggregates, pair_aggregates, failure_rows, jobs, figures, training_process)
    analysis = {"schema_version": 1, "complete": True, "registry_sha256": digest(campaign_dir / "run_registry.json"),
        "replicate_plan_sha256": digest(campaign_dir / "replicate_plan.json") if plan else None,
        "replicate_selection_sha256": digest(selection_path), "final_protocol_sha256": digest(final_protocol_path),
        "final_results_sha256": digest(final_results_path),
        "seeds": seeds, "aggregates": aggregates, "paired_aggregates": pair_aggregates,
        "failure_profiles": failure_rows, "figures": figures,
        "screening_winner_selected_before_final": training_process["winner"],
        "training_process_sha256": digest(output / "training_process.json"),
        "statistics_unit": "training seed; fixed initial states repeat across seeds; no pooled independent-binomial interval",
        "pairing": "same training seed and matching state/XML hashes; step differences only on jointly successful initial states"}
    json_write(output / "analysis.json", analysis)
    report_status.update(metric_claims_available=True, validation_passed=True)
    json_write(output / "report_status.json", report_status)
    (output / "progress_zh.md").write_text(
        "# 第二轮优化进展\n\n正式评测与统计汇总已完成。\n\n"
        f"已汇总 {len(metrics)} 个种子评测项、{len(episodes)} 条回合记录。"
        "实际指标、配对比较和限制见 [第二轮实验报告](second_round_report_zh.md)。\n\n"
        "独立轨迹与视频证据核验状态另见 `final_verification.json`；"
        "统计汇总完成不替代独立证据核验。\n", encoding="utf-8")
    print(json.dumps({"report": str(output / "second_round_report_zh.md"), "seed_evaluations": len(metrics),
                      "episodes_retained": len(episodes), "figures": figures}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
