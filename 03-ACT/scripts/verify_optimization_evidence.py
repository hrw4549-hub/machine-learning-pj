"""Independently recompute completed v2 rollout evidence; never run a policy.

Run after final completion with the project Python. OpenCV is imported only when
recorded videos exist. Before completion, only a blocked status report is written.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("summary.json", "protocol.json", "episodes.json", "episodes.csv", "trajectory.jsonl")
SEEDS = {11, 22, 33, 44, 55}
COUNTS = {"newholdout60": 60, "random200": 200}


def decode_json(text):
    def invalid(value):
        raise ValueError(f"Non-standard nonfinite JSON token: {value}")
    return json.loads(text, parse_constant=invalid)


def read_json(path):
    return decode_json(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def safe_path(root, value):
    relative = Path(value)
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError(f"Not a project-relative path: {value}")
    path = root / relative
    if root not in path.resolve().parents:
        raise ValueError(f"Path escapes project: {value}")
    if any(part.is_symlink() for part in [path, *path.parents] if root in part.parents):
        raise ValueError(f"Symbolic links are not accepted: {value}")
    return path


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def close(actual, expected):
    if expected is None:
        return actual is None
    return number(actual) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10)


def identity(row):
    value = row.get("initial_state_id", row.get("demo_id"))
    if not isinstance(value, str) or not value:
        raise ValueError("Missing episode identity")
    return value


def verify_trace(episodes, path, random_mode=False):
    """Use logged heights and order, never reported streaks, to derive success."""
    ids = [identity(row) for row in episodes]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate episode IDs")
    accumulators = [{"trace_rows": 0, "streak": 0, "max_streak": 0,
                     "first_height_step": None, "first_success_step": None,
                     "maximum_height_m": None, "nonfinite_steps": [],
                     "invalid_action_events": [], "issues": []} for _ in episodes]
    previous_episode = -1
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            trace = decode_json(line)
            index, step = trace.get("episode"), trace.get("step")
            if not integer(index) or not 0 <= index < len(episodes):
                raise ValueError(f"Trace line {line_number}: invalid episode index")
            if index < previous_episode:
                raise ValueError(f"Trace line {line_number}: episode ordering moved backwards")
            previous_episode = index
            row, acc = episodes[index], accumulators[index]
            issue = acc["issues"].append
            if not integer(step) or step != acc["trace_rows"] + 1:
                issue(f"Trace line {line_number}: nonconsecutive/duplicate step {step}")
            if acc["invalid_action_events"]:
                issue("Trace continues after a rejected, unexecuted policy action")
            if "invalid_action" in trace:
                # Random evaluator logs this event before env.step; it is not an executed action.
                acc["invalid_action_events"].append(trace)
                if not random_mode or row.get("status") != "failure" or row.get("failure_reason") != "invalid_policy_action":
                    issue("Unexecuted invalid-action event does not match the recorded failure")
                if step != row.get("steps", -1) + 1:
                    issue("Invalid-action event is not immediately after the last executed step")
                payload = trace["invalid_action"]
                if isinstance(payload, list) and len(payload) == 7 and all(number(value) for value in payload):
                    issue("Rejected-action payload is finite 7D, contradicting the evaluator's rejection condition")
                continue
            if identity(trace) != ids[index]:
                issue("Trace episode identity differs from its episode index")
            acc["trace_rows"] += 1
            action = trace.get("action")
            if (not isinstance(action, list) or len(action) != 7
                    or any(not number(v) or v < -1.0 or v > 1.0 for v in action)):
                issue(f"Executed action at step {step} is not finite 7D control in [-1,1]")
            height, reward = trace.get("height_above_table_m"), trace.get("reward")
            observed_finite = number(height) and number(reward)
            if random_mode:
                proprio = trace.get("proprio", {})
                for key, size in (("robot0_joint_pos", 7), ("robot0_gripper_qpos", 2)):
                    values = proprio.get(key)
                    if not isinstance(values, list) or len(values) != size:
                        issue(f"Missing or malformed {key} at step {step}")
                        observed_finite = False
                    elif not all(number(v) for v in values):
                        observed_finite = False
                if trace.get("finite") is not observed_finite:
                    issue(f"finite flag disagrees with recorded state/reward at step {step}")
            finite = observed_finite
            if not finite:
                acc["nonfinite_steps"].append(step)
                if (row.get("status") != "failure" or row.get("failure_reason") != "nonfinite_simulation_state"
                        or step != row.get("steps")):
                    issue(f"Nonfinite transition at step {step} is not the terminal recorded numerical failure")
            above = finite and height > 0.04
            acc["streak"] = acc["streak"] + 1 if above else 0
            acc["max_streak"] = max(acc["max_streak"], acc["streak"])
            if above and acc["first_height_step"] is None:
                acc["first_height_step"] = step
            if acc["streak"] >= 20 and acc["first_success_step"] is None:
                acc["first_success_step"] = step
            if acc["first_success_step"] is not None and step > acc["first_success_step"]:
                issue("Rollout continued after first sustained success")
            if not integer(trace.get("success_streak")) or trace.get("success_streak") != acc["streak"]:
                issue(f"Stored streak disagrees with height-derived streak at step {step}")
            if "height_success" in trace and trace["height_success"] is not above:
                issue(f"height_success flag is wrong at step {step}")
            # The random evaluator stops before updating maxima on a nonfinite terminal row.
            if finite:
                acc["maximum_height_m"] = height if acc["maximum_height_m"] is None else max(acc["maximum_height_m"], height)
    checked = []
    for index, (row, acc) in enumerate(zip(episodes, accumulators)):
        issue = acc["issues"].append
        status, steps = row.get("status"), row.get("steps")
        if row.get("episode") != index:
            issue("Episode index/order mismatch")
        if not integer(steps) or not 0 <= steps <= 400:
            issue("Episode steps must be an integer in [0,400]")
        if acc["trace_rows"] != steps:
            issue(f"Incomplete executed trace: {acc['trace_rows']} rows for {steps} steps; no missing-terminal-step exception")
        if status not in {"success", "timeout", "failure", "error"}:
            issue(f"Unrecognized episode status: {status}")
        if status == "error":
            issue("An error episode cannot pass a completed-final evidence audit")
        if status == "success":
            if acc["first_success_step"] is None or row.get("completion_steps") != acc["first_success_step"] or steps != acc["first_success_step"]:
                issue("Success/completion step is not the first height-derived 20-step hold")
        else:
            if row.get("completion_steps") is not None or acc["first_success_step"] is not None:
                issue("Unsuccessful episode contradicts completion/height-derived sustained success")
            if status == "timeout" and steps != 400:
                issue("Timeout must execute exactly 400 steps")
            if status in {"failure", "error"} and not row.get("failure_reason"):
                issue("Failure/error has no recorded reason")
        if row.get("first_height_success_step") != acc["first_height_step"]:
            issue("First height-success step differs from the trace")
        if row.get("max_consecutive_success_steps") != acc["max_streak"]:
            issue("Maximum hold streak differs from the trace")
        if not close(row.get("max_cube_height_above_table_m"), acc["maximum_height_m"]):
            issue("Maximum cube height differs from the trace")
        checked.append({"episode": index, "id": ids[index], "recorded_status": status, "recorded_steps": steps,
                        **acc, **({"original_failure_or_error_record": row} if status in {"failure", "error"} else {})})
    return checked


def verify_csv(path, episodes):
    issues = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(episodes):
        return ["CSV and JSON episode counts differ"]
    for index, (actual, expected) in enumerate(zip(rows, episodes)):
        for key in ("episode", "status", "steps", "completion_steps", "max_consecutive_success_steps"):
            if key not in actual:
                issues.append(f"CSV lacks required column {key}")
        id_column = "initial_state_id" if "initial_state_id" in expected else "demo_id"
        if id_column not in actual:
            issues.append(f"CSV lacks required identity column {id_column}")
        for key, value in actual.items():
            wanted = expected.get(key)
            if wanted is None:
                match = value == ""
            elif number(wanted):
                try:
                    match = close(float(value), wanted)
                except (TypeError, ValueError):
                    match = False
            else:
                match = value == str(wanted)
            if not match:
                issues.append(f"CSV row {index} field {key} differs from JSON")
    return issues


def verify_video(path, expected_frames, width, height, fps=20):
    import cv2
    capture = cv2.VideoCapture(str(path))
    issues, frames = [], 0
    if not capture.isOpened():
        capture.release()
        return {"path": str(path), "decoded_frames": 0, "expected_frames": expected_frames, "issues": ["Video decoder could not open file"]}
    try:
        advertised = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        actual_fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(actual_fps) or abs(actual_fps - fps) > 0.05:
            issues.append(f"Video FPS {actual_fps} differs from {fps}")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames += 1
            if frame is None or frame.shape != (height, width, 3):
                issues.append(f"Decoded frame {frames} has unexpected dimensions")
        if expected_frames is not None and frames != expected_frames:
            issues.append(f"Decoded {frames} frames; expected {expected_frames} from episode execution")
        if not math.isfinite(advertised) or int(round(advertised)) != frames:
            issues.append(f"Container frame count {advertised} differs from decoded {frames}")
    finally:
        capture.release()
    return {"path": str(path), "decoded_frames": frames, "expected_frames": expected_frames,
            "fps": actual_fps if math.isfinite(actual_fps) else None, "issues": issues}


def verify_evaluation(root, run, label, job, result_record, expected_ids, input_hashes, artifacts):
    output = safe_path(root, run["evals"][label])
    report = {"method": run["method"], "demos": run["demos"], "seed": run["seed"],
              "evaluation": label, "output": str(output.relative_to(root)).replace("\\", "/"), "issues": []}
    issue = report["issues"].append
    for name in REQUIRED:
        relative = (output / name).relative_to(root).as_posix()
        actual = sha256(output / name)
        if job.get("artifact_sha256", {}).get(relative) != actual:
            issue(f"Runner artifact hash missing or changed: {relative}")
        artifacts[relative] = actual
    summary, protocol, episodes = (read_json(output / name) for name in REQUIRED[:3])
    if artifacts[(output / "summary.json").relative_to(root).as_posix()] != result_record["summary_sha256"]:
        issue("Summary differs from frozen final_results")
    count = COUNTS[label]
    if len(episodes) != count or protocol.get("selected_ids") != expected_ids or [identity(row) for row in episodes] != expected_ids:
        issue("Episode count/order differs from the frozen initial-state IDs")
    state_fingerprints = []
    for entry in protocol.get("initial_states", []):
        state_id = entry.get("id", entry.get("demo_id"))
        state_sha = entry.get("state_sha256_float64_le", entry.get("state_sha256"))
        xml_sha = entry.get("model_xml_sha256")
        if not state_sha or not xml_sha:
            issue("Initial state is missing its state/XML fingerprint")
        state_fingerprints.append((state_id, state_sha, xml_sha))
    if [entry[0] for entry in state_fingerprints] != expected_ids:
        issue("Protocol state/XML fingerprint order differs from frozen IDs")
    report["initial_state_fingerprint_sha256"] = hashlib.sha256(json.dumps(state_fingerprints).encode()).hexdigest()
    if protocol.get("checkpoint_sha256") != run["checkpoint_sha256"]:
        issue("Protocol checkpoint differs from registry")
    for key, expected in input_hashes.items():
        if protocol.get(key) != expected:
            issue(f"Protocol frozen input hash mismatch: {key}")
    criterion = protocol.get("success_protocol", protocol)
    if any(criterion.get(key) != expected for key, expected in {"height_margin_m": 0.04, "hold_steps": 20, "control_freq_hz": 20, "horizon": 400}.items()):
        issue("Success protocol differs from 4cm/20 consecutive steps/20Hz/400 steps")
    if (protocol.get("execution_horizon") != 1 or protocol.get("temporal_coeff") != 0.01
            or protocol.get("temporal_ensemble") != ("--temporal-ensemble" in run["policy_flags"])):
        issue("Policy execution differs from frozen registry flags")
    if label == "random200" and protocol.get("purpose") != "sealed_holdout":
        issue("Random final protocol is not marked sealed_holdout")
    checked = verify_trace(episodes, output / "trajectory.jsonl", random_mode=label == "random200")
    report["episodes"] = checked
    for row in checked:
        report["issues"].extend(f"{row['id']}: {message}" for message in row["issues"])
    report["issues"].extend(verify_csv(output / "episodes.csv", episodes))
    counts = Counter(row.get("status") for row in episodes)
    successes = [row["completion_steps"] for row in episodes if row.get("status") == "success"]
    report["recorded_outcomes"] = dict(counts)
    for key, expected in {"complete": True, "planned_episodes": count, "executed_episodes": count,
                          "successes": counts["success"], "timeouts": counts["timeout"],
                          "failures": counts["failure"], "error_episodes": counts["error"]}.items():
        actual = summary.get(key)
        matches = actual is True if key == "complete" else integer(actual) and actual == expected
        if not matches:
            issue(f"Summary {key} disagrees with episode records")
    if not close(summary.get("success_rate"), counts["success"] / count):
        issue("Summary success rate disagrees with the fixed denominator")
    if summary.get("completion_steps_values_success_only") != successes:
        issue("Summary completion-step sequence differs from successful episodes")
    if not all(integer(step) for step in successes):
        issue("Successful completion-step list is not integer-valued")
    else:
        for key, expected in {"completion_steps_mean_success_only": statistics.mean(successes) if successes else None,
                              "completion_steps_median_success_only": statistics.median(successes) if successes else None}.items():
            if not close(summary.get(key), expected):
                issue(f"Summary {key} disagrees with successful episodes")
    command = job.get("specification", {}).get("command", [])
    if label == "random200":
        video_count = protocol.get("video_first_n")
        if not integer(video_count) or video_count < 0:
            raise ValueError("Random protocol lacks a nonnegative video_first_n")
        commanded_videos = 0
        if "--video" in command:
            position = command.index("--video") + 1
            commanded_videos = int(command[position]) if position < len(command) and not command[position].startswith("--") else 1
        if commanded_videos != video_count:
            issue("Random video plan differs between protocol and evaluator command")
    else:
        if not isinstance(command, list) or not command:
            raise ValueError("Stored evaluator command is needed to establish its video plan")
        video_count = len(episodes) if "--video" in command else 0
    expected_videos = {f"{i:03d}_{identity(row)}.mp4": row for i, row in enumerate(episodes) if i < video_count}
    actual_videos = {path.name for path in output.glob("*.mp4")}
    if actual_videos != set(expected_videos):
        issue("Video inventory does not match the recorded video plan")
    kwargs = protocol.get("env_kwargs_effective", protocol.get("env_args_effective", {}).get("env_kwargs", {}))
    cameras, image_height, image_width = kwargs.get("camera_names"), kwargs.get("camera_heights"), kwargs.get("camera_widths")
    videos = []
    if actual_videos and (not isinstance(cameras, list) or not integer(image_height) or not integer(image_width)):
        raise ValueError("Video dimensions cannot be established from protocol camera settings")
    for name in sorted(actual_videos):
        relative = (output / name).relative_to(root).as_posix()
        artifacts[relative] = sha256(output / name)
        row = next((row for i, row in enumerate(episodes) if name == f"{i:03d}_{identity(row)}.mp4"), None)
        expected_frames = None if row is None else row["steps"] + 1
        if row is not None and row.get("failure_reason") == "nonfinite_simulation_state":
            expected_frames -= 1  # Both evaluators stop before writing the nonfinite terminal frame.
        video = verify_video(output / name, expected_frames, image_width * len(cameras), image_height)
        video["path"] = relative
        videos.append(video)
        report["issues"].extend(f"{name}: {message}" for message in video["issues"])
    report["video_verification"] = {"requested_episodes": min(video_count, len(episodes)), "videos": videos,
                                    "status": "checked" if videos else "missing_requested_videos" if video_count else "not_requested_no_video_claim"}
    report["passed"] = not report["issues"]
    return report


def verify(root):
    report = {"schema_version": 1, "complete": False, "passed": False, "issues": [], "warnings": [],
              "sealed_outcomes_opened": False, "artifact_sha256": {}, "evaluations": [],
              "verified_at_utc": datetime.now(timezone.utc).isoformat(),
              "verifier_source_sha256": sha256(Path(__file__)),
              "scope": "Registry final rollouts only; no simulation rerun, external demo directories or model retraining."}
    artifacts = report["artifact_sha256"]
    registry_path, status_path = root / "optimization/run_registry.json", root / "optimization/status.json"
    registry = read_json(registry_path) if registry_path.is_file() else {}
    if registry.get("complete") is not True:
        report["issues"].append("Final registry is missing/incomplete; no sealed evaluations were opened")
        return report
    status = read_json(status_path) if status_path.is_file() else {}
    if status.get("stages", {}).get("final", {}).get("status") != "complete" or status.get("active_job"):
        report["issues"].append("Final stage is not complete or a job is active; no sealed evaluations were opened")
        return report
    # From here onward completed result documents and evaluation files may be read.
    report["sealed_outcomes_opened"] = True
    verifier_copy = root / "scripts/verify_optimization_evidence.py"
    if verifier_copy.is_file() and sha256(verifier_copy) == report["verifier_source_sha256"]:
        artifacts["scripts/verify_optimization_evidence.py"] = report["verifier_source_sha256"]

    def load(relative, expected=None):
        path = safe_path(root, relative)
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if expected is not None and actual != expected:
            raise ValueError(f"Frozen metadata hash mismatch: {relative}")
        artifacts[relative] = actual
        return decode_json(data.decode("utf-8-sig"))

    try:
        if load("optimization/run_registry.json") != registry or load("optimization/status.json") != status:
            raise ValueError("Completion-gate metadata changed while opening the audit")
        report["registry_sha256"] = artifacts["optimization/run_registry.json"]
        protocol = load("optimization/final_protocol.json", registry["final_protocol_sha256"])
        report["final_protocol_sha256"] = artifacts["optimization/final_protocol.json"]
        results = load("optimization/final_results.json", status["stages"]["final"]["results_sha256"])
        report["final_results_sha256"] = artifacts["optimization/final_results.json"]
        selection = load("optimization/replicate_selection.json", protocol["replicate_selection_sha256"])
        plan = load("optimization/replicate_plan.json", selection["replicate_plan_sha256"])
        campaign = load("optimization/campaign.json", status["campaign_sha256"])
        if (results.get("complete") is not True or results.get("final_protocol_sha256") != report["final_protocol_sha256"]
                or selection.get("final_outcomes_used") is not False or protocol.get("no_training_or_selection_after_final") is not True
                or results.get("no_model_selected_using_final_results") is not True):
            raise ValueError("Final completeness/no-test-selection metadata is inconsistent")
        for value in (plan, selection, protocol):
            if value.get("campaign_sha256") != artifacts["optimization/campaign.json"]:
                raise ValueError("Frozen metadata refers to a different campaign")
        expected_models = {(row["candidate"]["name"], row["train_episodes"], row["seed"]) for row in plan["models"]}
        models = {(row["method"], row["demos"], row["seed"]): row for row in registry["runs"]}
        chosen_models = {(row["candidate"], row["train_episodes"], row["seed"]): row for row in selection["models"]}
        result_models = {(row["candidate"], row["train_episodes"], row["seed"]): row for row in results["models"]}
        if (not models or len(expected_models) != len(plan["models"]) or len(models) != len(registry["runs"])
                or len(chosen_models) != len(selection["models"]) or len(result_models) != len(results["models"])
                or not expected_models == set(models) == set(chosen_models) == set(result_models)):
            raise ValueError("Final model identities are incomplete, duplicated or inconsistent")
        model_ids = {row["model_id"] for row in selection["models"]}
        model_ids50 = {row["model_id"] for row in selection["models"] if row["train_episodes"] == 50}
        if (len(model_ids) != len(models) or set(protocol["holdout60_models"]) != model_ids
                or set(protocol["random200_models"]) != model_ids50
                or protocol["deployment_model_id_selected_before_final"] != selection["deployment_model_id"]):
            raise ValueError("Final protocol model/deployment lists differ from pre-test selection")
        for method, demos in {(key[0], key[1]) for key in models}:
            if {key[2] for key in models if key[:2] == (method, demos)} != SEEDS:
                raise ValueError("A method/demo group lacks the five frozen training seeds")
        split_path = campaign["final_split"]
        split = safe_path(root, split_path)
        artifacts[split_path] = sha256(split)
        if artifacts[split_path] != protocol["input_sha256"][split_path]:
            raise ValueError("Final split changed")
        holdout_ids = split.read_text(encoding="utf-8-sig").split()
        random_manifest = load(campaign["random_holdout"], protocol["input_sha256"][campaign["random_holdout"]])
        if random_manifest.get("complete") is not True or random_manifest.get("purpose") != "sealed_holdout" or random_manifest.get("count") != 200:
            raise ValueError("Random initial-state manifest is not the complete sealed set")
        random_ids = [row["id"] for row in random_manifest["episodes"]]
        if len(set(holdout_ids)) != 60 or len(holdout_ids) != 60 or len(set(random_ids)) != 200 or len(random_ids) != 200:
            raise ValueError("Frozen initial-state ID counts are incorrect or duplicated")
        frozen_random_states = [(row["id"], row["state_sha256_float64_le"], row["model_xml_sha256"])
                                for row in random_manifest["episodes"]]
        state_fingerprints = {"random200": hashlib.sha256(json.dumps(frozen_random_states).encode()).hexdigest()}
        for key, run in models.items():
            selected, final = chosen_models[key], result_models[key]
            for field in ("checkpoint", "checkpoint_sha256", "step"):
                if run[field] != selected["chosen"][field] or run[field] != final[field]:
                    raise ValueError(f"Final model changed its pre-test {field}: {key}")
            if run["policy_flags"] != selected["policy_flags"] or run["policy_flags"] != final["policy_flags"]:
                raise ValueError(f"Final model changed policy flags: {key}")
            if protocol["selected_checkpoint_sha256"].get(run["checkpoint"]) != run["checkpoint_sha256"]:
                raise ValueError(f"Weight is absent from the pre-test final protocol: {key}")
            checkpoint = safe_path(root, run["checkpoint"])
            if run["checkpoint"] not in artifacts:
                artifacts[run["checkpoint"]] = sha256(checkpoint)
            if artifacts[run["checkpoint"]] != run["checkpoint_sha256"]:
                raise ValueError(f"Selected weight changed: {key}")
            evaluations = {"newholdout60", "random200"} if run["demos"] == 50 else {"newholdout60"}
            if set(run["evals"]) != evaluations or run.get("stage") != "final":
                raise ValueError(f"Incorrect final evaluation set: {key}")
            for label in sorted(evaluations):
                frozen_label = "holdout60" if label == "newholdout60" else label
                job_id = f"final_{run['method']}_train{run['demos']}_seed{run['seed']}_{frozen_label}"
                job = status["jobs"].get(job_id, {})
                if job.get("status") != "complete" or job.get("output") != run["evals"][label] or final[frozen_label]["output"] != run["evals"][label]:
                    raise ValueError(f"Final evaluation does not have its completed runner job: {job_id}")
                inputs = ({"dataset_sha256": protocol["input_sha256"][campaign["final_dataset"]],
                           "split_sha256": protocol["input_sha256"][split_path]} if label == "newholdout60" else
                          {"manifest_sha256": protocol["input_sha256"][campaign["random_holdout"]]})
                try:
                    evaluation = verify_evaluation(root, run, label, job, final[frozen_label],
                                                   holdout_ids if label == "newholdout60" else random_ids, inputs, artifacts)
                except Exception as exc:
                    evaluation = {"method": run["method"], "demos": run["demos"], "seed": run["seed"],
                                  "evaluation": label, "output": run["evals"][label], "passed": False,
                                  "issues": [f"Evidence could not be verified: {type(exc).__name__}: {exc}"]}
                report["evaluations"].append(evaluation)
                fingerprint = evaluation.get("initial_state_fingerprint_sha256")
                if fingerprint is not None:
                    if label in state_fingerprints and state_fingerprints[label] != fingerprint:
                        evaluation["issues"].append("State/XML fingerprints differ from the frozen random manifest or other models in the same evaluation set")
                        evaluation["passed"] = False
                    state_fingerprints.setdefault(label, fingerprint)
                report["issues"].extend(f"{job_id}: {message}" for message in evaluation["issues"])
        # A consistent snapshot must survive the whole audit, including video decoding.
        for relative, wanted in artifacts.items():
            if sha256(safe_path(root, relative)) != wanted:
                report["issues"].append(f"Evidence changed during audit: {relative}")
        report["complete"] = True
        report["passed"] = not report["issues"]
        report["validated_model_count"] = len(models)
        report["validated_evaluation_count"] = len(report["evaluations"])
        video_reports = [video for row in report["evaluations"] for video in row.get("video_verification", {}).get("videos", [])]
        report["video_files_checked"] = len(video_reports)
        report["decoded_video_count"] = sum(not video["issues"] and video["decoded_frames"] > 0 for video in video_reports)
        if not video_reports and not any(row.get("video_verification", {}).get("requested_episodes", 0) for row in report["evaluations"]):
            report["warnings"].append("No registry videos were requested/provided; this audit makes no demonstration-video claim")
        report["limitations"] = ["Logged traces are checked; physics and camera observations are not independently re-simulated.",
                                 "Ordinary HDF5 initial states are checked by recorded IDs/source hash and cross-model state/XML fingerprints, not by rereading each HDF5 state.",
                                 "Random protocol fingerprints are compared directly with the frozen manifest metadata; NPZ/XML asset byte checks are performed by the package validator.",
                                 "External demonstration directories and V1 videos are outside this registry audit.",
                                 "Ordinary evaluator nonfinite terminal-step trace gaps fail the audit; no silent exception.",
                                 "Validly recorded policy failures remain failures; error episodes block passing."]
    except Exception as exc:
        report["issues"].append(f"Audit stopped: {type(exc).__name__}: {exc}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    output = safe_path(root, "optimization/report/final_verification.json")
    try:
        report = verify(root)
    except Exception as exc:
        report = {"schema_version": 1, "complete": False, "passed": False, "sealed_outcomes_opened": False,
                  "artifact_sha256": {}, "evaluations": [], "issues": [f"Completion gate failed: {type(exc).__name__}: {exc}"]}
    write_json(output, report)
    print(json.dumps({"output": str(output), "complete": report["complete"], "passed": report["passed"],
                      "evaluations": len(report["evaluations"]), "issues": len(report["issues"]),
                      "sealed_outcomes_opened": report["sealed_outcomes_opened"]}, ensure_ascii=False, indent=2))
    return 0 if report["complete"] and report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
