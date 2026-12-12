"""Record all 60 held-out episodes for the preselected model after final completion.

This is a replay for presentation, not another test score. It never changes the
frozen registry, selections or source results. --dry-run launches no GPU process.
An incomplete attempt can resume into a new directory. A completed replay that
disagrees with formal evidence stops for investigation; it is never automatically
rerun until a favorable sample appears. All failed evidence is retained.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("summary.json", "protocol.json", "episodes.json", "episodes.csv", "trajectory.jsonl")
OUTCOME_SCOPE = "same_outcomes_steps_non_action_traces_and_success_actions_timeout_actions_may_differ"
HISTORICAL_VERIFIER = "optimization/demos/diagnostics/create_optimization_demo_strict_original.py"


def module(root, filename):
    spec = importlib.util.spec_from_file_location("demo_" + Path(filename).stem, root / "scripts" / filename)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_fingerprinted(path):
    data = Path(path).read_bytes()
    return json.loads(data.decode("utf-8-sig")), hashlib.sha256(data).hexdigest()


def save_json(root, path, value, runner, audit, frozen=False):
    path = audit.safe_path(root, path.relative_to(root).as_posix())
    audit.safe_path(root, path.with_name(path.name + ".tmp").relative_to(root).as_posix())
    (runner.freeze_json if frozen else runner.atomic_json)(path, value)


def completion_gate(root):
    registry_path = root / "optimization/run_registry.json"
    registry = read(registry_path) if registry_path.is_file() else {}
    if registry.get("complete") is not True:
        return None, None, "Final registry is missing/incomplete; no outcomes were opened"
    status_path = root / "optimization/status.json"
    status = read(status_path) if status_path.is_file() else {}
    if status.get("stages", {}).get("final", {}).get("status") != "complete" or status.get("active_job"):
        return None, None, "Final stage is not complete or a campaign job is active; no evaluation files were opened"
    return registry, status, None


def model_id(run):
    return f"{run['method']}_train{run['demos']}_seed{run['seed']}"


def load_context(root, registry, status, runner, audit, summaries):
    checked = {}

    def check(relative, expected=None):
        actual = runner.digest(audit.safe_path(root, relative))
        if expected is not None and actual != expected:
            raise ValueError(f"Frozen input changed: {relative}")
        if relative in checked and checked[relative] != actual:
            raise ValueError(f"Input changed during plan preparation: {relative}")
        checked[relative] = actual
        return actual

    def load(name):
        relative = "optimization/" + name
        value, sha = read_fingerprinted(audit.safe_path(root, relative))
        check(relative, sha)
        return value

    if load("run_registry.json") != registry or load("status.json") != status:
        raise ValueError("Completion-gate metadata changed")
    campaign, plan = load("campaign.json"), load("replicate_plan.json")
    selected, protocol, results = load("replicate_selection.json"), load("final_protocol.json"), load("final_results.json")
    for relative, expected in [
        ("optimization/campaign.json", status["campaign_sha256"]),
        ("optimization/replicate_plan.json", selected["replicate_plan_sha256"]),
        ("optimization/replicate_selection.json", protocol["replicate_selection_sha256"]),
        ("optimization/replicate_selection.json", status["stages"]["replicate"]["selection_sha256"]),
        ("optimization/final_protocol.json", registry["final_protocol_sha256"]),
        ("optimization/final_protocol.json", results["final_protocol_sha256"]),
        ("optimization/final_results.json", status["stages"]["final"]["results_sha256"]),
    ]:
        check(relative, expected)
    for document in (plan, selected, protocol):
        if document["campaign_sha256"] != checked["optimization/campaign.json"]:
            raise ValueError("Documents belong to different campaigns")
    final_records = summaries.validate_registry(registry, plan, selected, protocol, results)
    for relative, expected in campaign["execution_source_sha256"].items():
        check(relative, expected)
    for relative in (campaign["final_dataset"], campaign["final_split"]):
        check(relative, protocol["input_sha256"][relative])
    ids = audit.safe_path(root, campaign["final_split"]).read_text(encoding="utf-8-sig").split()
    if len(ids) != 60 or len(set(ids)) != 60:
        raise ValueError("The frozen held-out split must contain exactly 60 unique IDs")
    by_id = {model_id(row): row for row in registry["runs"]}
    deployment_id = selected["deployment_model_id"]
    if deployment_id not in by_id:
        raise ValueError("Preselected deployment model is absent from final registry")

    def source(run):
        output = run["evals"]["newholdout60"]
        job = status["jobs"].get(f"final_{model_id(run)}_holdout60", {})
        if job.get("status") != "complete" or job.get("output") != output:
            raise ValueError("Formal replay source lacks its completed runner job")
        paths = {}
        for name in REQUIRED:
            relative = (Path(output) / name).as_posix()
            expected = job.get("artifact_sha256", {}).get(relative)
            if expected is None:
                raise ValueError(f"Missing formal evidence fingerprint: {relative}")
            paths[relative] = check(relative, expected)
        rows = read(audit.safe_path(root, output) / "episodes.json")
        if len(rows) != 60 or [audit.identity(row) for row in rows] != ids:
            raise ValueError("Formal source does not match all 60 frozen initial states")
        if any(row.get("status") not in {"success", "failure", "timeout"} for row in rows):
            raise ValueError("Formal source has incomplete/error episodes")
        final = final_records[summaries.model_key(run)]["holdout60"]
        check((Path(output) / "summary.json").as_posix(), final["summary_sha256"])
        return rows, paths, job, final

    roles = [("deployment", by_id[deployment_id])]
    deployment_rows, _, _, _ = source(by_id[deployment_id])
    # This extra model is selected only for post-hoc failure illustration, never deployment/scoring.
    if all(row["status"] == "success" for row in deployment_rows):
        for identity in sorted(by_id):
            if identity == deployment_id:
                continue
            rows, _, _, _ = source(by_id[identity])
            if any(row["status"] in {"failure", "timeout"} for row in rows):
                roles.append(("posthoc_failure_case", by_id[identity]))
                break
    targets = []
    for role, run in roles:
        rows, fingerprints, job, final = source(run)
        check(run["checkpoint"], run["checkpoint_sha256"])
        source_protocol = read(audit.safe_path(root, run["evals"]["newholdout60"]) / "protocol.json")
        if run["policy_flags"] not in ([], ["--temporal-ensemble"]):
            raise ValueError("Unexpected frozen policy flags")
        expected_inputs = {"dataset_sha256": protocol["input_sha256"][campaign["final_dataset"]],
                           "split_sha256": protocol["input_sha256"][campaign["final_split"]]}
        formal_audit = audit.verify_evaluation(root, run, "newholdout60", job, final, ids, expected_inputs, {})
        if not formal_audit["passed"]:
            raise ValueError(f"Formal replay source failed independent evidence checks: {model_id(run)}: {formal_audit['issues'][:3]}")
        base = "deployment_holdout60_replay" if role == "deployment" else "failure_case_" + model_id(run) + "_holdout60_replay"
        targets.append({"role": role, "model_id": model_id(run), "method": run["method"], "demos": run["demos"],
            "seed": run["seed"], "checkpoint": run["checkpoint"], "checkpoint_sha256": run["checkpoint_sha256"],
            "policy_flags": run["policy_flags"], "policy_seed": source_protocol["seed"], "gl": source_protocol["gl"],
            "formal_output": run["evals"]["newholdout60"], "formal_artifact_sha256": fingerprints,
            "formal_successes": sum(row["status"] == "success" for row in rows),
            "output_base": "optimization/demos/" + base})
    for name in ("create_optimization_demo.py", "verify_optimization_evidence.py", "summarize_optimization.py"):
        check("scripts/" + name)
    return {"schema_version": 1, "deployment_model_id_selected_before_final": deployment_id,
            "selection_rule": "Deployment is frozen before final. If it has no failure/timeout, record the lexicographically first final model_id with at least one failure/timeout, using all 60 episodes.",
            "posthoc_failure_model_changes_deployment": False, "counts_against_official_test_denominator": False,
            "failure_case_available": len(targets) > 1 or any(row["status"] != "success" for row in deployment_rows),
            "dataset": campaign["final_dataset"], "split_file": campaign["final_split"], "selected_ids": ids,
            "deadline_epoch": campaign["deadline_epoch"], "max_job_seconds": min(43200, campaign["max_job_seconds"]),
            "minimum_free_bytes": campaign["minimum_free_bytes"], "runtime_identity": campaign["runtime_identity"],
            "input_sha256": checked, "targets": targets}


def equal_number(left, right, tolerance=1e-8):
    if left is None or right is None:
        return left is right
    return (isinstance(left, (float, int)) and isinstance(right, (float, int))
            and math.isfinite(left) and math.isfinite(right)
            and math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance))


def replay_path(root, target, relative, audit):
    base = audit.safe_path(root, target["output_base"])
    path = audit.safe_path(root, relative)
    if path.parent != base.parent or not re.fullmatch(re.escape(base.name) + r"(?:_attempt\d{3,})?", path.name):
        raise ValueError("Replay output is outside this target's dedicated demo directories")
    source = audit.safe_path(root, target["formal_output"])
    if path == source or source in path.parents:
        raise ValueError("Formal source directories are read-only")
    return path


def equal_trace_value(left, right):
    """Compare every non-action field, including future fields, without relaxing 1e-8."""
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(equal_trace_value(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equal_trace_value(a, b) for a, b in zip(left, right))
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) or isinstance(right, (int, float)):
        return equal_number(left, right)
    return left == right


def compare_traces(source, replay, rows, audit, outcome_review=False):
    issues, differences = [], {}
    statuses = {row["demo_id"]: row["status"] for row in rows}
    with source.open(encoding="utf-8-sig") as a, replay.open(encoding="utf-8-sig") as b:
        for index, (left, right) in enumerate(zip_longest(a, b), 1):
            if left is None or right is None:
                issues.append("Replay and formal source have different trace lengths")
                break
            expected, actual = audit.decode_json(left), audit.decode_json(right)
            if not equal_trace_value({k: v for k, v in expected.items() if k != "action"},
                                     {k: v for k, v in actual.items() if k != "action"}):
                issues.append(f"Trace line {index} non-action evidence differs from formal source")
            x, y = expected.get("action", []), actual.get("action", [])
            if len(x) != 7 or len(y) != 7 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in x + y):
                issues.append(f"Trace line {index} has invalid action dimensions/values")
                continue
            deltas = [abs(u - v) for u, v in zip(x, y)]
            differing = [not equal_number(u, v) for u, v in zip(x, y)]
            if any(differing):
                identity = expected.get("demo_id")
                record = differences.setdefault(identity, {"demo_id": identity, "status": statuses.get(identity),
                    "differing_rows": 0, "differing_values": 0, "first_step": expected.get("step"),
                    "last_step": expected.get("step"), "max_absolute_action_difference": 0.0})
                record["differing_rows"] += 1
                record["differing_values"] += sum(differing)
                record["last_step"] = expected.get("step")
                record["max_absolute_action_difference"] = max(record["max_absolute_action_difference"], max(deltas))
                if not outcome_review or record["status"] != "timeout":
                    issues.append(f"Trace line {index} action differs for {record['status']} episode {identity}")
    return issues, list(differences.values())


def verify_replay(root, target, output, plan, plan_sha, runner, audit, check_budget=lambda: None, trusted_receipt_sha=None,
                  outcome_review=False, persist=True):
    check_budget()
    output = replay_path(root, target, output.relative_to(root).as_posix(), audit)
    receipt_path = audit.safe_path(root, (output / "demo_verification.json").relative_to(root).as_posix())
    previous_receipt, strict_receipt, strict_sha = None, None, None
    if outcome_review:
        historical_sha = runner.digest(audit.safe_path(root, HISTORICAL_VERIFIER))
        if historical_sha != plan["input_sha256"]["scripts/create_optimization_demo.py"]:
            raise ValueError("Archived strict verifier differs from the historical demo plan")
        strict_receipt, strict_sha = read_fingerprinted(receipt_path)
        if (strict_receipt.get("complete") is not True or strict_receipt.get("passed") is not False
                or not strict_receipt.get("issues") or strict_receipt.get("demo_plan_sha256") != plan_sha
                or strict_receipt.get("model_id") != target["model_id"] or strict_receipt.get("role") != target["role"]
                or strict_receipt.get("formal_output") != target["formal_output"]
                or strict_receipt.get("replay_output") != output.relative_to(root).as_posix()
                or strict_receipt.get("formal_artifact_sha256") != target["formal_artifact_sha256"]):
            raise ValueError("Outcome review requires the exact completed failed strict receipt for this plan")
        expected_files = {(output / name).relative_to(root).as_posix() for name in REQUIRED}
        expected_files.update((output / f"{index:03d}_{identity}.mp4").relative_to(root).as_posix()
                              for index, identity in enumerate(plan["selected_ids"]))
        if set(strict_receipt["artifact_sha256"]) != expected_files:
            raise ValueError("Original failed strict receipt must bind all five records and all 60 videos")
        for relative, sha in strict_receipt["artifact_sha256"].items():
            if runner.digest(audit.safe_path(root, relative)) != sha:
                raise ValueError(f"Original failed replay artifact changed: {relative}")
        outcome_path = output / "demo_outcome_verification.json"
        if outcome_path.exists():
            previous_receipt = read(outcome_path)
    elif receipt_path.exists():
        receipt, receipt_sha = read_fingerprinted(receipt_path)
        if (receipt.get("complete") is not True or receipt.get("passed") is not True
                or receipt.get("demo_plan_sha256") != plan_sha or receipt.get("model_id") != target["model_id"]
                or receipt.get("role") != target["role"] or receipt.get("formal_output") != target["formal_output"]
                or receipt.get("replay_output") != output.relative_to(root).as_posix()
                or receipt.get("formal_artifact_sha256") != target["formal_artifact_sha256"]):
            raise ValueError("Existing replay verification is failed or belongs to another plan; evidence is preserved")
        expected_files = {(output / name).relative_to(root).as_posix() for name in REQUIRED}
        expected_files.update((output / f"{index:03d}_{identity}.mp4").relative_to(root).as_posix()
                              for index, identity in enumerate(plan["selected_ids"]))
        if set(receipt["artifact_sha256"]) != expected_files:
            raise ValueError("Cached replay inventory must contain the five records and all 60 videos")
        if trusted_receipt_sha is not None:
            if receipt_sha != trusted_receipt_sha or runner.digest(receipt_path) != trusted_receipt_sha:
                raise ValueError("Replay verification receipt changed after completion")
            for relative, expected in receipt["artifact_sha256"].items():
                check_budget()
                if runner.digest(audit.safe_path(root, relative)) != expected:
                    raise ValueError(f"Verified replay artifact changed: {relative}")
            return receipt
        # A crash may occur between receipt creation and status commit. Recheck it fully.
        previous_receipt = receipt
    issues, hashes = [], {}
    source = audit.safe_path(root, target["formal_output"])
    for relative, expected in target["formal_artifact_sha256"].items():
        if runner.digest(audit.safe_path(root, relative)) != expected:
            raise ValueError(f"Formal source changed: {relative}")
    for name in REQUIRED:
        path = audit.safe_path(root, (output / name).relative_to(root).as_posix())
        hashes[path.relative_to(root).as_posix()] = runner.digest(path)
    formal_protocol, replay_protocol = read(source / "protocol.json"), read(output / "protocol.json")
    protocol_fields = ("checkpoint_sha256", "dataset_sha256", "split_sha256", "selected_ids", "initial_states", "seed",
        "height_margin_m", "hold_steps", "control_freq_hz", "horizon", "execution_horizon", "temporal_ensemble", "temporal_coeff",
        "env_kwargs_effective", "packages", "image_convention", "gl", "gl_effective_after_robosuite_import")
    for field in protocol_fields:
        if formal_protocol.get(field) != replay_protocol.get(field):
            issues.append(f"Replay protocol differs from formal source: {field}")
    if outcome_review and formal_protocol != replay_protocol:
        issues.append("Outcome review requires exact equality of the entire formal/replay protocol, including additional fields")
    formal_rows, rows = read(source / "episodes.json"), read(output / "episodes.json")
    if len(rows) != 60 or [audit.identity(row) for row in rows] != plan["selected_ids"]:
        raise ValueError("Replay must contain all 60 frozen episodes in original order")
    exact_fields = ("episode", "demo_id", "status", "steps", "completion_steps", "first_height_success_step", "max_consecutive_success_steps", "failure_reason")
    for expected, actual in zip(formal_rows, rows):
        for field in exact_fields:
            if expected.get(field) != actual.get(field):
                issues.append(f"{actual['demo_id']}: {field} differs from formal source")
        for field in ("max_cube_height_above_table_m", "table_height_m"):
            if not equal_number(expected.get(field), actual.get(field)):
                issues.append(f"{actual['demo_id']}: {field} differs beyond 1e-8 tolerance")
    checked = audit.verify_trace(rows, output / "trajectory.jsonl")
    issues += [f"{row['id']}: {message}" for row in checked for message in row["issues"]]
    issues += audit.verify_csv(output / "episodes.csv", rows)
    trace_issues, action_differences = compare_traces(source / "trajectory.jsonl", output / "trajectory.jsonl", rows, audit, outcome_review)
    issues += trace_issues
    formal_summary, summary = read(source / "summary.json"), read(output / "summary.json")
    for field in ("complete", "planned_episodes", "executed_episodes", "successes", "success_rate", "timeouts", "failures", "error_episodes",
                  "completion_steps_values_success_only", "completion_steps_mean_success_only", "completion_steps_median_success_only"):
        if summary.get(field) != formal_summary.get(field):
            issues.append(f"Replay summary differs from formal source: {field}")
    if summary.get("complete") is not True:
        issues.append("Replay evaluator did not finish")
    kwargs = replay_protocol["env_kwargs_effective"]
    width, height = int(kwargs["camera_widths"]) * len(kwargs["camera_names"]), int(kwargs["camera_heights"])
    expected_videos = {f"{i:03d}_{row['demo_id']}.mp4": row for i, row in enumerate(rows)}
    if {path.name for path in output.glob("*.mp4")} != set(expected_videos):
        issues.append("Video inventory must contain exactly all 60 fixed episodes")
    videos = []
    for name, row in expected_videos.items():
        check_budget()
        path = audit.safe_path(root, (output / name).relative_to(root).as_posix())
        if not path.is_file():
            issues.append(f"Missing video: {name}")
            continue
        expected_frames = row["steps"] + 1 - int(row.get("failure_reason") == "nonfinite_simulation_state")
        video = audit.verify_video(path, expected_frames, width, height, fps=20)
        video["path"] = path.relative_to(root).as_posix()
        video["demo_id"], video["status"] = row["demo_id"], row["status"]
        videos.append(video)
        hashes[video["path"]] = runner.digest(path)
        issues += [f"{name}: {message}" for message in video["issues"]]
        check_budget()
    for relative, expected in {**target["formal_artifact_sha256"], **hashes}.items():
        if runner.digest(audit.safe_path(root, relative)) != expected:
            issues.append(f"Evidence changed during replay verification: {relative}")
    receipt = {"schema_version": 1, "complete": True, "passed": not issues, "demo_plan_sha256": plan_sha,
        "verified_utc": previous_receipt["verified_utc"] if previous_receipt else runner.utc(), "model_id": target["model_id"], "role": target["role"],
        "counts_against_official_test_denominator": False, "formal_output": target["formal_output"],
        "replay_output": output.relative_to(root).as_posix(), "formal_artifact_sha256": target["formal_artifact_sha256"],
        "artifact_sha256": hashes, "episodes": rows, "video_verification": videos, "issues": issues,
        "comparison": "All 60 IDs, initial-state hashes, statuses, steps and full action/height/streak traces; numeric tolerance 1e-8."}
    if outcome_review:
        if not action_differences:
            issues.append("Scoped outcome review requires documented timeout action differences")
        if runner.digest(receipt_path) != strict_sha or strict_receipt["artifact_sha256"] != hashes:
            issues.append("Original strict receipt or bound replay evidence changed during review")
        receipt.update(verification_scope=OUTCOME_SCOPE, strict_replay_passed=False,
            strict_failure_receipt=receipt_path.relative_to(root).as_posix(), strict_failure_receipt_sha256=strict_sha,
            action_differences=action_differences,
            successful_episodes_full_trace_equal=sum(row["status"] == "success" for row in rows)
                if not trace_issues else None,
            review_source_sha256={"scripts/create_optimization_demo.py": runner.digest(root / "scripts/create_optimization_demo.py")},
            historical_verifier_source_sha256={HISTORICAL_VERIFIER: historical_sha},
            comparison="All outcomes, steps, initial states, protocols and non-action trace fields match at unchanged 1e-8; all success actions match. Timeout actions may differ as quantified; strict replay verification remains failed.",
            passed=not issues)
        receipt_path = audit.safe_path(root, (output / "demo_outcome_verification.json").relative_to(root).as_posix())
    if persist:
        save_json(root, receipt_path, receipt, runner, audit, frozen=True)
    if issues:
        raise ValueError(f"Replay differs or videos failed verification; preserved {receipt_path}: {issues[:3]}")
    return receipt


def command(root, python, target, output, plan):
    return [str(python), str(root / "scripts/evaluate.py"), "--checkpoint", str(root / target["checkpoint"]),
            "--dataset", str(root / plan["dataset"]), "--split-file", str(root / plan["split_file"]),
            "--output", str(output), "--episodes", "0", "--horizon", "400", "--height-margin", "0.04", "--hold-seconds", "1.0",
            "--execution-horizon", "1", "--temporal-coeff", "0.01", "--seed", str(target["policy_seed"]),
            "--gl", target["gl"], "--device", "cuda", "--video", *target["policy_flags"]]


def check_deadline(plan):
    if time.time() >= plan["deadline_epoch"] - 30:
        raise TimeoutError("Original 72-hour campaign deadline reached; no new GPU work is allowed")


def run_target(root, python, target, plan, plan_sha, state, state_path, runner, audit):
    started = time.monotonic()
    def check_job_budget():
        check_deadline(plan)
        if time.monotonic() - started >= plan["max_job_seconds"] - 30:
            raise TimeoutError("Replay and its verification reached the single-job 12-hour limit")
    check_job_budget()
    job = state["jobs"].setdefault(target["role"], {"attempts": [], "status": "pending"})
    base = audit.safe_path(root, target["output_base"])
    output = replay_path(root, target, job["output"] if job.get("output") else target["output_base"], audit)
    summary_path = audit.safe_path(root, (output / "summary.json").relative_to(root).as_posix())
    if output.exists() and summary_path.is_file():
        try:
            complete = read(summary_path).get("complete") is True
        except (json.JSONDecodeError, UnicodeDecodeError):
            complete = False
        if complete:
            trusted_sha = job.get("verification_sha256") if job.get("status") == "complete" else None
            result = verify_replay(root, target, output, plan, plan_sha, runner, audit,
                                   check_job_budget, trusted_receipt_sha=trusted_sha)
            job.update(status="complete", output=output.relative_to(root).as_posix(),
                       verification_sha256=runner.digest(output / "demo_verification.json"))
            save_json(root, state_path, state, runner, audit)
            return result
    check_deadline(plan)
    if shutil.disk_usage(root).free < plan["minimum_free_bytes"]:
        raise RuntimeError("Free space is below the original campaign reserve; no automatic deletion")
    number = len(job["attempts"]) + 1
    while True:
        output = base if number == 1 else base.with_name(base.name + f"_attempt{number:03d}")
        log = audit.safe_path(root, f"optimization/demos/logs/{target['role']}_attempt{number:03d}.log")
        if not output.exists() and not log.exists():
            break
        number += 1
    output = replay_path(root, target, output.relative_to(root).as_posix(), audit)
    log.parent.mkdir(parents=True, exist_ok=True)
    args = command(root, python, target, output, plan)
    attempt = {"number": number, "started_utc": runner.utc(), "command": args,
               "output": output.relative_to(root).as_posix(), "log": log.relative_to(root).as_posix()}
    job["attempts"].append(attempt)
    job.update(status="running", output=attempt["output"])
    save_json(root, state_path, state, runner, audit)
    process = None
    try:
        with log.open("xb") as stream:
            environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            process = subprocess.Popen(args, cwd=root, stdout=stream, stderr=subprocess.STDOUT, env=environment,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            state["active_process"] = {"pid": process.pid, "role": target["role"], "started_utc": attempt["started_utc"]}
            save_json(root, state_path, state, runner, audit)
            while process.poll() is None:
                check_job_budget()
                if shutil.disk_usage(root).free < plan["minimum_free_bytes"]:
                    raise RuntimeError("Free space fell below the campaign reserve")
                time.sleep(2)
        attempt["returncode"] = process.returncode
        if process.returncode:
            raise RuntimeError(f"Replay process exited {process.returncode}; inspect {log}")
        result = verify_replay(root, target, output, plan, plan_sha, runner, audit, check_job_budget)
        job.update(status="complete", verification_sha256=runner.digest(output / "demo_verification.json"))
        return result
    except BaseException as exc:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        job.update(status="failed", error=repr(exc))
        attempt["error"] = repr(exc)
        raise
    finally:
        state["active_process"] = None
        attempt["finished_utc"], attempt["elapsed_seconds"] = runner.utc(), time.monotonic() - started
        if log.is_file():
            attempt["log_sha256"] = runner.digest(log)
        save_json(root, state_path, state, runner, audit)


def write_index(root, plan, receipts, runner, audit):
    lines = ["# PJ7 最终模型演示录像", "", f"正式部署模型：`{plan['deployment_model_id_selected_before_final']}`（在最终测试前选定）。", "",
        "每个录像目录包含固定测试集全部 60 个回合，顺序与正式评测一致，没有按成功与否删选视频。录像是已完成测试的复现，不增加测试分母，也不改变模型或 checkpoint。", "",
        "标记为事后失败案例的额外模型，仅按冻结结果中 model_id 字典序选取，用于解释失败；它不是重新选择的部署模型。", ""]
    if not plan["failure_case_available"]:
        lines += ["此次冻结 holdout60 结果没有可展示的失败/超时回合，因此不虚构失败视频。", ""]
    scoped = any(receipt.get("verification_scope") == OUTCOME_SCOPE for receipt in receipts)
    if scoped:
        lines += ["**严格动作轨迹复现未通过。以下录像只通过结果一致性复核：所有 60 回合的状态、步数、初态、协议、非动作轨迹一致；成功回合动作一致，超时回合部分动作存在差异。原始失败回执完整保留，不能宣称全部轨迹精确复现。**", ""]
    labels = {"success": "成功", "timeout": "超时", "failure": "失败"}
    for target, receipt in zip(plan["targets"], receipts):
        title = "部署模型" if target["role"] == "deployment" else "事后失败案例"
        lines += [f"## {title}：{target['model_id']}", "", f"来源：`{target['formal_output']}`；权重：`{target['checkpoint']}`。", "",
                  "|序号|初态|正式/复现状态|执行步数|完整视频|", "|---:|---|---|---:|---|"]
        for row, video in zip(receipt["episodes"], receipt["video_verification"]):
            relative = Path(video["path"]).relative_to("optimization/demos").as_posix()
            lines.append(f"|{row['episode']}|{row['demo_id']}|{labels[row['status']]}|{row['steps']}|[播放]({relative})|")
        if receipt.get("verification_scope") == OUTCOME_SCOPE:
            lines += ["", f"结果一致性复核：60/60 状态与步数一致，{receipt['successful_episodes_full_trace_equal']} 个成功回合完整轨迹一致（数值容差仍为 1e-8）。全部 60 个视频均逐帧解码检查尺寸、20 FPS 与帧数。以下超时动作差异不计作轨迹复现成功，也不改变正式评测结果。", "",
                "|超时回合|差异动作行数|差异动作分量数|首/末差异步|最大动作绝对差|", "|---|---:|---:|---|---:|"]
            for difference in receipt["action_differences"]:
                lines.append(f"|{difference['demo_id']}|{difference['differing_rows']}|{difference['differing_values']}|{difference['first_step']} / {difference['last_step']}|{difference['max_absolute_action_difference']:.12g}|")
            original = Path(receipt["strict_failure_receipt"]).relative_to("optimization/demos").as_posix()
            lines += ["", f"保留的 [严格复现失败回执]({original})；本次复核不会修改该回执或 demo_status.json。", ""]
        else:
            lines += ["", "全部回合已逐项核对初态哈希、状态、步数、动作/高度/保持时长轨迹，并逐帧解码核对尺寸、20 FPS 和帧数。离散状态和步数必须一致，动作/高度数值容差为 1e-8。", ""]
    path = audit.safe_path(root, "optimization/demos/演示索引.md")
    content = "\n".join(lines) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError("Existing demo index differs; refusing to overwrite")
    else:
        temporary = audit.safe_path(root, path.with_name(path.name + ".tmp").relative_to(root).as_posix())
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    return path


def review_existing(root, context, runner, audit, dry_run=False):
    """Read/decode a completed failed replay; never launch an evaluator or edit its status."""
    plan_path = audit.safe_path(root, "optimization/demos/demo_plan.json")
    plan, plan_sha = read_fingerprinted(plan_path)
    # The failed replay retains the verifier source identity used when it ran.
    # This explicitly separate review binds its new verifier version in its own receipt.
    revised = json.loads(json.dumps(context))
    revised["input_sha256"]["scripts/create_optimization_demo.py"] = plan["input_sha256"]["scripts/create_optimization_demo.py"]
    if revised != plan:
        raise ValueError("Existing demo plan differs from the frozen formal context")
    if runner.digest(audit.safe_path(root, HISTORICAL_VERIFIER)) != plan["input_sha256"]["scripts/create_optimization_demo.py"]:
        raise ValueError("Historical strict verifier archive does not match the unchanged demo plan")
    state_path = audit.safe_path(root, "optimization/demos/demo_status.json")
    state, state_sha = read_fingerprinted(state_path)
    if state.get("demo_plan_sha256") != plan_sha or state.get("active_process"):
        raise ValueError("Existing demo status belongs to another plan or still owns a process")
    for target in plan["targets"]:
        job = state.get("jobs", {}).get(target["role"], {})
        if job.get("status") != "failed" or not job.get("output"):
            raise ValueError("Review requires an existing completed failed replay for every target; it never reruns")
        replay_path(root, target, job["output"], audit)
    if dry_run:
        return {"ready": True, "dry_run": True, "gpu_launched": False, "verification_scope": OUTCOME_SCOPE,
                "strict_replay_passed": False, "files_written": False}
    with runner.campaign_lock(audit.safe_path(root, "optimization/.runner.lock")):
        receipts = [verify_replay(root, target, root / state["jobs"][target["role"]]["output"], plan, plan_sha,
                                 runner, audit, outcome_review=True) for target in plan["targets"]]
        if runner.digest(state_path) != state_sha or runner.digest(plan_path) != plan_sha:
            raise ValueError("Original demo status/plan changed during outcome review")
        for relative, expected in context["input_sha256"].items():
            if runner.digest(audit.safe_path(root, relative)) != expected:
                raise ValueError(f"Formal/review source changed: {relative}")
        index = write_index(root, plan, receipts, runner, audit)
        result = {"schema_version": 1, "complete": True, "passed": True, "demo_plan_sha256": plan_sha,
            "verification_scope": OUTCOME_SCOPE, "strict_replay_passed": False,
            "counts_against_official_test_denominator": False, "recorded_models": len(receipts), "recorded_episodes": 60 * len(receipts),
            "original_demo_status": state_path.relative_to(root).as_posix(), "original_demo_status_sha256": state_sha,
            "review_source_sha256": {"scripts/create_optimization_demo.py": context["input_sha256"]["scripts/create_optimization_demo.py"]},
            "historical_verifier_source_sha256": {HISTORICAL_VERIFIER: plan["input_sha256"]["scripts/create_optimization_demo.py"]},
            "index": index.relative_to(root).as_posix(), "index_sha256": runner.digest(index),
            "verification_files": {row["replay_output"] + "/demo_outcome_verification.json": runner.digest(root / row["replay_output"] / "demo_outcome_verification.json") for row in receipts}}
        save_json(root, root / "optimization/demos/demo_verification.json", result, runner, audit, frozen=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--review-existing-replay", action="store_true", help="CPU-only scoped outcome review of existing failed replay; never rerun or alter strict evidence")
    args = parser.parse_args()
    root = args.root.resolve()
    registry, status, blocked = completion_gate(root)
    if blocked:
        print(json.dumps({"ready": False, "dry_run": args.dry_run, "reason": blocked, "gpu_launched": False}, indent=2))
        return 0 if args.dry_run else 2
    runner = module(root, "run_optimization.py")
    audit = module(root, "verify_optimization_evidence.py")
    summaries = module(root, "summarize_optimization.py")
    plan = load_context(root, registry, status, runner, audit, summaries)
    if args.review_existing_replay:
        result = review_existing(root, plan, runner, audit, dry_run=args.dry_run)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    python = root / ".venv-repro" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if args.dry_run:
        print(json.dumps({"ready": True, "dry_run": True, "gpu_launched": False, "plan": plan,
                          "remaining_hours": max(0, (plan["deadline_epoch"] - time.time()) / 3600)}, ensure_ascii=False, indent=2))
        return 0
    if Path(sys.executable).resolve() != python.resolve():
        raise RuntimeError(f"Run this script with the clean campaign interpreter: {python}")
    if "include-system-site-packages = false" not in (python.parent.parent / "pyvenv.cfg").read_text(encoding="utf-8"):
        raise RuntimeError("The replay interpreter must be an independent clean virtual environment")
    if runner.runtime_identity(str(python)) != plan["runtime_identity"]:
        raise RuntimeError("Runtime differs from the frozen campaign; no GPU replay launched")
    with runner.campaign_lock(audit.safe_path(root, "optimization/.runner.lock")), runner.prevent_system_sleep():
        directory = audit.safe_path(root, "optimization/demos")
        directory.mkdir(parents=True, exist_ok=True)
        plan_path = audit.safe_path(root, "optimization/demos/demo_plan.json")
        state_path = audit.safe_path(root, "optimization/demos/demo_status.json")
        save_json(root, plan_path, plan, runner, audit, frozen=True)
        plan_sha = runner.digest(plan_path)
        state = read(state_path) if state_path.exists() else {"schema_version": 1, "demo_plan_sha256": plan_sha, "jobs": {}, "active_process": None}
        if state["demo_plan_sha256"] != plan_sha:
            raise ValueError("Demo status belongs to another frozen plan")
        active = state.get("active_process")
        if active and runner.process_alive(active["pid"]):
            raise RuntimeError("A prior replay child is still alive; GPU work must remain serial")
        # Recheck after obtaining the same OS lock used by the training/evaluation campaign.
        _, latest_status, blocked = completion_gate(root)
        if blocked or latest_status != status:
            raise RuntimeError("Formal campaign changed before replay launch")
        receipts = [run_target(root, python, target, plan, plan_sha, state, state_path, runner, audit) for target in plan["targets"]]
        for relative, expected in plan["input_sha256"].items():
            if runner.digest(audit.safe_path(root, relative)) != expected:
                raise ValueError(f"Formal source/input changed during replay: {relative}")
        index = write_index(root, plan, receipts, runner, audit)
        result = {"schema_version": 1, "complete": True, "passed": True, "demo_plan_sha256": plan_sha,
                  "strict_replay_passed": True,
                  "counts_against_official_test_denominator": False, "recorded_models": len(receipts), "recorded_episodes": 60 * len(receipts),
                  "index": index.relative_to(root).as_posix(), "index_sha256": runner.digest(index),
                  "verification_files": {row["replay_output"] + "/demo_verification.json": runner.digest(root / row["replay_output"] / "demo_verification.json") for row in receipts}}
        save_json(root, directory / "demo_verification.json", result, runner, audit, frozen=True)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Demo replay stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)
