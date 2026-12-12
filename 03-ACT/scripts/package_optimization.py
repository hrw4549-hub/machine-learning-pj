"""Package completed v2 evidence without changing the frozen experiment or v1 delivery.

Standard library only; no model import, GPU work, training or evaluation is launched.
--dry-run inventories an unfinished campaign without opening sealed outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "pj7_task3/"
MANIFEST_MEMBER = PREFIX + "package/manifest.json"
DATASETS = (
    "inputs/lift_data/data/raw/low_dim_v15.hdf5",
    "inputs/lift_data/data/processed/lift_ph_image128_90demos.hdf5",
    "optimization/data/lift_image128_train100.hdf5",
)
TREES = ("src", "scripts", "configs", "tests", "docs", "vendor/act", "inputs",
         "optimization", "runs", "reports", "figures", "videos", "presentations")
SKIP_PARTS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules", "delivery", "package"}
ARCHIVES = {".zip", ".7z", ".tar", ".tgz", ".gz", ".rar"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def safe_path(root, value):
    """Accept only project-relative regular paths, never links or traversal."""
    relative = Path(value)
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError(f"Expected a project-relative path: {value}")
    path = root / relative
    if root not in path.resolve().parents:
        raise ValueError(f"Path escapes project: {value}")
    if any(part.is_symlink() for part in [path, *path.parents] if part != root and root in part.parents):
        raise ValueError(f"Symbolic links are not included: {value}")
    return path


def gate(root, metadata_only=False):
    """No final outcomes are opened until registry AND final stage are complete."""
    registry_path, status_path = root / "optimization/run_registry.json", root / "optimization/status.json"
    registry = read_json(registry_path) if registry_path.is_file() else {}
    blockers = []
    if registry.get("complete") is not True:
        blockers.append("run_registry.json is missing or incomplete")
        # status.jobs can contain partial final summaries; do not open those during screening.
        return registry, {}, blockers
    status = read_json(status_path) if not metadata_only and status_path.is_file() else {}
    if not metadata_only:
        if status.get("stages", {}).get("final", {}).get("status") != "complete":
            blockers.append("runner final stage is not complete")
        if status.get("active_job"):
            blockers.append("runner still has an active job")
    if blockers:
        return registry, status, blockers
    report_path = root / "optimization/report/analysis.json"
    report_status_path = root / "optimization/report/report_status.json"
    if not (root / "optimization/report/final_verification.json").is_file():
        blockers.append("Run scripts/verify_optimization_evidence.py to produce the independent final audit")
    if ((root / "optimization/demos/demo_plan.json").is_file()
            and not (root / "optimization/demos/demo_verification.json").is_file()):
        blockers.append("Demo recording was planned but its complete verification is missing")
    if not report_path.is_file() or not report_status_path.is_file():
        blockers.append("Run scripts/summarize_optimization.py to produce the final report")
    else:
        report_status = read_json(report_status_path)
        if not (report_status.get("validation_passed") is True
                and report_status.get("metric_claims_available") is True):
            blockers.append("Final report has not passed its validation")
    return registry, status, blockers


def selected_checkpoints(root):
    """Keep closed-loop selections, including screening; exclude best/last weights."""
    selected = {}
    for path in sorted((root / "optimization/selections").glob("*.json")):
        chosen = read_json(path)["chosen"]
        checkpoint, sha = chosen["checkpoint"], chosen["checkpoint_sha256"]
        safe_path(root, checkpoint)
        if checkpoint in selected and selected[checkpoint] != sha:
            raise ValueError(f"Conflicting selected weight hashes: {checkpoint}")
        selected[checkpoint] = sha
    selection_path = root / "optimization/replicate_selection.json"
    if selection_path.is_file():
        for model in read_json(selection_path)["models"]:
            chosen = model["chosen"]
            checkpoint, sha = chosen["checkpoint"], chosen["checkpoint_sha256"]
            safe_path(root, checkpoint)
            if checkpoint in selected and selected[checkpoint] != sha:
                raise ValueError(f"Conflicting selected weight hashes: {checkpoint}")
            selected[checkpoint] = sha
    return selected


def excluded_reason(relative, selected, light):
    parts = Path(relative).parts
    if any(part in SKIP_PARTS or part.startswith(".venv") for part in parts):
        return "environment/cache/previous package"
    path = Path(relative)
    if path.name.startswith(".") or path.suffix.lower() in {".pyc", ".pyo", ".tmp", ".partial", ".lock"}:
        return "temporary/cache/lock"
    if path.suffix.lower() in ARCHIVES:
        return "previous archive"
    if path.suffix.lower() in {".pt", ".pth", ".ckpt"} and relative not in selected:
        return "unselected checkpoint; recorded evidence retained"
    if path.suffix.lower() in {".hdf5", ".h5"}:
        if relative not in DATASETS:
            return "unregistered dataset"
        if light:
            return "light mode: restore the exact dataset before reproduction"
    return None


def inventory(root, selected, light=False):
    files = set(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in
                {".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".pdf", ".pptx", ".docx"})
    for directory in TREES:
        base = root / directory
        if not base.exists():
            continue
        for parent, directories, names in os.walk(base, followlinks=False):
            directories[:] = sorted(name for name in directories if name not in SKIP_PARTS and not name.startswith(".venv"))
            for name in names:
                files.add(Path(parent) / name)
    included, excluded = [], []
    for path in sorted(files):
        relative = path.relative_to(root).as_posix()
        reason = excluded_reason(relative, selected, light)
        if reason:
            excluded.append({"path": relative, "bytes": path.stat().st_size, "reason": reason})
            continue
        safe_path(root, relative)
        if not path.is_file():
            raise ValueError(f"Nonregular source: {relative}")
        included.append({"path": relative, "bytes": path.stat().st_size})
    names = [row["path"].casefold() for row in included]
    if len(names) != len(set(names)):
        raise ValueError("Case-insensitive archive path collision")
    return included, excluded


def validate_trace_coverage(details, model_id, evaluation):
    """The normal evaluator omits only the terminal nonfinite-state trace row."""
    exceptions = []
    for row in details:
        count, steps = row["trace_rows"], row["steps"]
        if row["status"] in {"success", "timeout"}:
            if count != steps or row["trace_source"] != "trajectory":
                raise ValueError(f"Incomplete successful/timeout trajectory: {model_id}/{evaluation}/{row['initial_state_id']}")
        elif count != steps:
            if (evaluation == "newholdout60" and row["failure_reason"] == "nonfinite_simulation_state"
                    and count == steps - 1):
                exceptions.append({"model_id": model_id, "evaluation": evaluation,
                    "initial_state_id": row["initial_state_id"], "steps": steps, "trace_rows": count,
                    "reason": "Frozen evaluate.py records the nonfinite terminal step in episodes.json before appending its trace; preceding finite steps are present."})
            else:
                raise ValueError(f"Incomplete failure trajectory: {model_id}/{evaluation}/{row['initial_state_id']}")
    return exceptions


def validate_demo_evidence(root, check, load_json, deployment_id):
    """Bind every advertised replay video and receipt to the packaged bytes."""
    plan_path = "optimization/demos/demo_plan.json"
    if not (root / plan_path).is_file():
        return None
    plan = load_json(plan_path)
    result = load_json("optimization/demos/demo_verification.json")
    if (result.get("complete") is not True or result.get("passed") is not True
            or result.get("counts_against_official_test_denominator") is not False):
        raise ValueError("Planned presentation replays have not passed their separate verification")
    check(plan_path, result["demo_plan_sha256"])
    index = "optimization/demos/演示索引.md"
    if result.get("index") != index:
        raise ValueError("Demo index is outside its fixed presentation path")
    check(index, result["index_sha256"])
    scope = "same_outcomes_steps_non_action_traces_and_success_actions_timeout_actions_may_differ"
    scoped = result.get("verification_scope") == scope
    if result.get("verification_scope") is not None and not scoped:
        raise ValueError("Unknown demo verification scope")
    if not scoped and result.get("strict_replay_passed") is False:
        raise ValueError("Failed strict replay requires explicit scoped outcome review")
    review_module = review_audit = review_runner = None
    if scoped:
        if result.get("strict_replay_passed") is not False or result.get("original_demo_status") != "optimization/demos/demo_status.json":
            raise ValueError("Outcome review must preserve and advertise the failed strict replay")
        check(result["original_demo_status"], result["original_demo_status_sha256"])
        if set(result.get("review_source_sha256", {})) != {"scripts/create_optimization_demo.py"}:
            raise ValueError("Outcome review lacks its exact verifier source identity")
        check("scripts/create_optimization_demo.py", result["review_source_sha256"]["scripts/create_optimization_demo.py"])
        historical = "optimization/demos/diagnostics/create_optimization_demo_strict_original.py"
        if result.get("historical_verifier_source_sha256") != {historical: plan["input_sha256"]["scripts/create_optimization_demo.py"]}:
            raise ValueError("Outcome review must bind the archived historical strict verifier")
        check(historical, plan["input_sha256"]["scripts/create_optimization_demo.py"])
        spec = importlib.util.spec_from_file_location("package_outcome_review", root / "scripts/create_optimization_demo.py")
        review_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(review_module)
        review_audit = review_module.module(root, "verify_optimization_evidence.py")
        review_runner = review_module.module(root, "run_optimization.py")
    for relative, wanted in plan["input_sha256"].items():
        if scoped and relative == "scripts/create_optimization_demo.py":
            continue  # Original recorder version remains bound by the unchanged plan/failed receipt.
        check(relative, wanted)
    ids = plan["selected_ids"]
    targets = {row["model_id"]: row for row in plan["targets"]}
    roles = [row["role"] for row in plan["targets"]]
    if (len(ids) != 60 or len(set(ids)) != 60 or len(targets) != len(plan["targets"])
            or roles not in (["deployment"], ["deployment", "posthoc_failure_case"])
            or plan.get("deployment_model_id_selected_before_final") != deployment_id
            or plan["targets"][0]["model_id"] != deployment_id):
        raise ValueError("Demo plan differs from the preselected deployment/all-60-episode protocol")
    seen = set()
    for relative, wanted in result["verification_files"].items():
        receipt = load_json(relative)
        check(relative, wanted)
        identity = receipt["model_id"]
        if identity in seen or identity not in targets:
            raise ValueError("Demo verification models differ from the frozen demo plan")
        seen.add(identity)
        target = targets[identity]
        base = safe_path(root, target["output_base"])
        output = safe_path(root, receipt["replay_output"])
        if (base.parent != root / "optimization/demos" or output.parent != base.parent
                or not re.fullmatch(re.escape(base.name) + r"(?:_attempt\d{3,})?", output.name)
                or relative != (output / ("demo_outcome_verification.json" if scoped else "demo_verification.json")).relative_to(root).as_posix()):
            raise ValueError("Demo receipt is outside its target's dedicated replay directory")
        if (receipt.get("complete") is not True or receipt.get("passed") is not True or receipt.get("issues")
                or receipt.get("demo_plan_sha256") != result["demo_plan_sha256"]
                or receipt.get("role") != target["role"] or receipt.get("formal_output") != target["formal_output"]
                or receipt.get("formal_artifact_sha256") != target["formal_artifact_sha256"]
                or receipt.get("counts_against_official_test_denominator") is not False):
            raise ValueError("A demo replay receipt is incomplete or belongs to another source")
        if scoped:
            strict_path = (output / "demo_verification.json").relative_to(root).as_posix()
            if (receipt.get("verification_scope") != scope or receipt.get("strict_replay_passed") is not False
                    or receipt.get("strict_failure_receipt") != strict_path
                    or receipt.get("review_source_sha256") != result["review_source_sha256"]
                    or receipt.get("historical_verifier_source_sha256") != result["historical_verifier_source_sha256"]):
                raise ValueError("Scoped receipt lacks the explicit failed-strict provenance")
            check(strict_path, receipt["strict_failure_receipt_sha256"])
            strict = load_json(strict_path)
            if (strict.get("passed") is not False or strict.get("complete") is not True
                    or strict.get("artifact_sha256") != receipt["artifact_sha256"]):
                raise ValueError("Outcome review must bind the original failed receipt and unchanged inventory")
            recomputed = review_module.verify_replay(root, target, output, plan, result["demo_plan_sha256"],
                review_runner, review_audit, outcome_review=True, persist=False)
            if recomputed != receipt:
                raise ValueError("Scoped receipt differs from independently recomputed outcome/action/video evidence")
        elif receipt.get("verification_scope") is not None or receipt.get("strict_replay_passed") is False:
            raise ValueError("Strict demo result cannot conceal a scoped/failed strict receipt")
        rows, videos = receipt["episodes"], receipt["video_verification"]
        expected_videos = [(output / f"{i:03d}_{identity}.mp4").relative_to(root).as_posix()
                           for i, identity in enumerate(ids)]
        expected_files = {(output / name).relative_to(root).as_posix() for name in
                          ("summary.json", "protocol.json", "episodes.json", "episodes.csv", "trajectory.jsonl")}
        expected_files.update(expected_videos)
        if (len(rows) != 60 or [row.get("demo_id") for row in rows] != ids
                or [row.get("episode") for row in rows] != list(range(60))
                or [video.get("path") for video in videos] != expected_videos
                or set(receipt["artifact_sha256"]) != expected_files):
            raise ValueError("Demo inventory must contain exactly the five records and all 60 fixed videos")
        for row, video in zip(rows, videos):
            if (row.get("status") not in {"success", "failure", "timeout"} or video.get("issues")
                    or video.get("demo_id") != row["demo_id"] or video.get("status") != row["status"]):
                raise ValueError("Demo video decode verification disagrees with its episode")
        for path, sha in receipt["artifact_sha256"].items():
            check(path, sha)
    if (seen != set(targets) or result["recorded_models"] != len(targets)
            or result["recorded_episodes"] != 60 * len(targets)):
        raise ValueError("Demo recording count differs from its all-60-episode plan")
    return {"models": len(targets), "videos": 60 * len(targets),
            "verification_scope": scope if scoped else "strict_full_trace", "strict_replay_passed": not scoped,
            "verification_sha256": check("optimization/demos/demo_verification.json")}


def validation(root, registry, status, selected):
    """Validate the frozen chain and existing evaluator evidence; execute no rollout."""
    hashes = {}
    validated = {}

    def check(relative, expected=None):
        path = safe_path(root, relative)
        if not path.is_file():
            raise FileNotFoundError(path)
        stat = path.stat()
        key = (relative, stat.st_size, stat.st_mtime_ns)
        actual = hashes.setdefault(key, digest(path)) if key not in hashes else hashes[key]
        if expected is not None and actual != expected:
            raise ValueError(f"SHA256 mismatch: {relative}")
        if relative in validated and validated[relative] != actual:
            raise ValueError(f"File changed during validation: {relative}")
        validated[relative] = actual
        return actual

    def load_json(relative):
        data = safe_path(root, relative).read_bytes()
        check(relative, hashlib.sha256(data).hexdigest())
        return json.loads(data.decode("utf-8-sig"))

    def load(name):
        return load_json("optimization/" + name)

    if load("run_registry.json") != registry or load("status.json") != status:
        raise ValueError("Runner status/registry changed after the completion gate")

    campaign, plan = load("campaign.json"), load("replicate_plan.json")
    selection, protocol, results = load("replicate_selection.json"), load("final_protocol.json"), load("final_results.json")
    analysis, report_status = load("report/analysis.json"), load("report/report_status.json")
    final_audit = load("report/final_verification.json")
    if (final_audit.get("schema_version") != 1 or final_audit.get("complete") is not True
            or final_audit.get("passed") is not True or final_audit.get("issues")):
        raise ValueError("Independent final evidence audit is incomplete or failed")
    campaign_sha = check("optimization/campaign.json", status["campaign_sha256"])
    for document in (plan, selection, protocol):
        if document.get("campaign_sha256") != campaign_sha:
            raise ValueError("Frozen documents belong to different campaigns")
    for relative, wanted in [
        ("optimization/selection.json", status["stages"]["screen"]["selection_sha256"]),
        ("optimization/selection.json", plan["screen_selection_sha256"]),
        ("optimization/replicate_plan.json", selection["replicate_plan_sha256"]),
        ("optimization/replicate_plan.json", analysis["replicate_plan_sha256"]),
        ("optimization/replicate_selection.json", status["stages"]["replicate"]["selection_sha256"]),
        ("optimization/replicate_selection.json", protocol["replicate_selection_sha256"]),
        ("optimization/replicate_selection.json", analysis["replicate_selection_sha256"]),
        ("optimization/final_protocol.json", registry["final_protocol_sha256"]),
        ("optimization/final_protocol.json", results["final_protocol_sha256"]),
        ("optimization/final_protocol.json", analysis["final_protocol_sha256"]),
        ("optimization/final_results.json", status["stages"]["final"]["results_sha256"]),
        ("optimization/final_results.json", analysis["final_results_sha256"]),
        ("optimization/run_registry.json", analysis["registry_sha256"]),
        ("optimization/run_registry.json", final_audit["registry_sha256"]),
        ("optimization/final_protocol.json", final_audit["final_protocol_sha256"]),
        ("optimization/final_results.json", final_audit["final_results_sha256"]),
    ]:
        check(relative, wanted)
    if (results.get("complete") is not True or results.get("no_model_selected_using_final_results") is not True
            or selection.get("final_outcomes_used") is not False or protocol.get("no_training_or_selection_after_final") is not True):
        raise ValueError("Missing frozen no-test-selection provenance")
    if not report_status.get("registry_complete") or report_status.get("validation_errors"):
        raise ValueError("Final report is incomplete or has validation errors")
    if analysis.get("complete") is not True or not analysis.get("figures"):
        raise ValueError("Final report is incomplete or has no figures; rerun the summarizer without --no-figures")
    if not final_audit.get("artifact_sha256"):
        raise ValueError("Independent audit has no artifact fingerprints")
    for relative, wanted in final_audit["artifact_sha256"].items():
        check(relative, wanted)
    for mapping in (campaign["execution_source_sha256"], campaign["config_sha256"], campaign["frozen_data_sha256"],
                    plan["input_sha256"], protocol["input_sha256"], selected):
        for relative, wanted in mapping.items():
            # config_sha256 uses recipe names; resolve through the frozen config table.
            check(campaign["configs"].get(relative, relative), wanted)
    for field in ("execution_source_sha256", "runtime_identity"):
        if plan[field] != campaign[field] or protocol[field] != campaign[field]:
            raise ValueError(f"Frozen {field} identities disagree")
    # Manifests bind NPZ/XML assets as well as the list of randomly generated states.
    for key, count, purpose in [("random_dev", 20, "development"), ("random_holdout", 200, "sealed_holdout")]:
        relative = campaign[key]
        manifest = read_json(safe_path(root, relative))
        if (manifest.get("complete") is not True or manifest.get("count") != count or manifest.get("purpose") != purpose
                or len(manifest.get("episodes", [])) != count):
            raise ValueError(f"Incomplete or incorrect random-state manifest: {relative}")
        parent = Path(relative).parent
        check((parent / manifest["states_file"]).as_posix(), manifest["states_file_sha256"])
        for episode in manifest["episodes"]:
            check((parent / episode["model_xml"]).as_posix(), episode["model_xml_sha256"])
    retention_path = root / "optimization/retention.json"
    retention = load("retention.json") if retention_path.is_file() else {"entries": []}
    removed = {row["path"]: row for row in retention["entries"]}
    for job_id, job in status["jobs"].items():
        if job.get("status") != "complete":
            continue  # Failed attempts and all their files/logs remain in the inventory.
        for relative, wanted in job["artifact_sha256"].items():
            path = safe_path(root, relative)
            if path.is_file():
                check(relative, wanted)
                continue
            receipt = removed.get(relative)
            if (relative in selected or not receipt or receipt.get("sha256") != wanted
                    or receipt.get("campaign_sha256") != campaign_sha or receipt.get("job_id") != job_id
                    or not re.fullmatch(r"step_\d{6}\.pt", path.name)
                    or Path(relative).parent.as_posix() != receipt.get("training_output")):
                raise ValueError(f"Missing artifact without a valid retention receipt: {relative}")
            for selection_path, selection_sha in receipt["selection_sha256"].items():
                check(selection_path, selection_sha)
                if read_json(safe_path(root, selection_path))["chosen"]["checkpoint"] == relative:
                    raise ValueError("Retention record removed a selected checkpoint")
    spec = importlib.util.spec_from_file_location("pj7_summary_for_package", root / "scripts/summarize_optimization.py")
    summary_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summary_module)
    result_records = summary_module.validate_registry(registry, plan, selection, protocol, results)
    frozen = protocol["input_sha256"]
    frozen_inputs = {"newholdout60": {"dataset_sha256": frozen[campaign["final_dataset"]],
                                     "split_sha256": frozen[campaign["final_split"]]},
                     "random200": {"manifest_sha256": frozen[campaign["random_holdout"]]}}
    fingerprints, eval_count, trace_exceptions = {}, 0, []
    for run in registry["runs"]:
        if selected.get(run["checkpoint"]) != run["checkpoint_sha256"]:
            raise ValueError("Final checkpoint is absent from packaged selections")
        for evaluation, output in run["evals"].items():
            safe_path(root, output)
            label = "holdout60" if evaluation == "newholdout60" else evaluation
            model_id = f"{run['method']}_train{run['demos']}_seed{run['seed']}"
            job = status["jobs"].get(f"final_{model_id}_{label}", {})
            if job.get("status") != "complete" or job.get("output") != output:
                raise ValueError(f"Final evaluation lacks its completed runner job: {model_id}/{label}")
            # Traces are required in the v2 handoff, including failed/timeout episodes.
            for name in ("trajectory.jsonl", "episodes.csv", "episodes.json", "summary.json", "protocol.json"):
                relative = (Path(output) / name).as_posix()
                if relative not in final_audit["artifact_sha256"]:
                    raise ValueError(f"Final audit does not cover required evaluation artifact: {relative}")
                check(relative)
            expected_sha = result_records[summary_module.model_key(run)][label]["summary_sha256"]
            loaded = summary_module.load_evaluation(root, run, evaluation, frozen_inputs, expected_sha)
            trace_exceptions.extend(validate_trace_coverage(loaded[1], model_id, evaluation))
            if evaluation in fingerprints and fingerprints[evaluation] != loaded[3]:
                raise ValueError("Final models used different initial states")
            fingerprints[evaluation] = loaded[3]
            eval_count += 1
    for stem in analysis["figures"]:
        for suffix in (".png", ".pdf", ".svg"):
            check("optimization/report/" + stem + suffix)
    check("optimization/report/second_round_report_zh.md")
    for name in DATASETS:
        check(name)
    demo_coverage = validate_demo_evidence(root, check, load_json, selection["deployment_model_id"])
    deployment = next(row for row in selection["models"] if row["model_id"] == selection["deployment_model_id"])
    return {"campaign_sha256": campaign_sha, "registry_sha256": check("optimization/run_registry.json"),
            "final_protocol_sha256": check("optimization/final_protocol.json"),
            "validated_model_count": len(registry["runs"]), "validated_evaluation_count": eval_count,
            "validated_sha256": validated,
            "successful_and_timeout_trajectories_complete": True, "failure_trace_exceptions": trace_exceptions,
            "presentation_replays": demo_coverage,
            "deployment": deployment, "datasets": [{"path": p, "sha256": check(p), "bytes": (root / p).stat().st_size} for p in DATASETS],
            "validated_at_utc": datetime.now(timezone.utc).isoformat()}


def generated_files(evidence, light):
    model = evidence["deployment"]
    chosen, flags = model["chosen"], " ".join(model["policy_flags"])
    checkpoint = chosen["checkpoint"]
    dataset_note = ("轻量包未包含三份 HDF5。先从本项目完整包恢复 package/missing_datasets.json 中列出的精确文件，"
                    "或使用原始 PJ7-Lift-Data.zip 执行下面的 prepare_inputs，再生成扩展图像。"
                    "仅下载官方 raw 文件不能恢复原交接视觉文件的字节哈希。" if light else
                    "完整包已包含 raw200、原视觉90和扩展视觉120（train100+valid20）三份 HDF5，无需再次获取附件。")
    readme = f"""# PJ7 任务3 第二轮优化交付

本包的最终评测、冻结选择和报告已通过打包前核验。具体指标见 optimization/report/second_round_report_zh.md；此说明不重复或推测指标。

{dataset_note}

先用系统 Python 3.9 校验压缩包：
```powershell
python scripts/package_optimization.py --verify-archive "C:/path/to/PJ7_Task3_Optimized.zip"
```
完整文件 SHA256 在 package/manifest.json，随机初态 NPZ/XML 与所有评测轨迹、失败记录一同保留。
只打包固定验证集选中的 checkpoint；best.pt、last.pt、未选 milestone 和虚拟环境未打包。
冻结 status/retention 保留原始训练归档的哈希，因此它们提到的被排除权重不表示本包损坏。

在解压后的 pj7_task3 根目录建立独立环境（64位 CPython 3.9，实测3.9.21）：
```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Python "C:/path/to/python.exe" -Venv .venv-repro -WithEval
.\\.venv-repro\\Scripts\\python.exe -m unittest discover -s tests -v
```
安装脚本固定 CUDA12.6/PyTorch2.6，并处理本项目记录的 Windows robosuite DLL/WGL 兼容修补。
实测环境与独立环境验证记录见 optimization/clean_environment_verification.json。跨硬件/系统不承诺逐位相同。

演示模型在 final 前已选定为 `{model['model_id']}`，不是按测试成功率选出的最好种子。使用其原始推理选项复现：
```powershell
.\\.venv-repro\\Scripts\\python.exe scripts/evaluate.py --checkpoint "{checkpoint}" --dataset inputs/lift_data/data/raw/low_dim_v15.hdf5 --split-file optimization/data/splits/test.txt --output reproduction/deployment_holdout60 --horizon 400 --execution-horizon 1 {flags}
.\\.venv-repro\\Scripts\\python.exe scripts/evaluate_randomized.py --checkpoint "{checkpoint}" --initial-states-file optimization/random_holdout/manifest.json --output reproduction/deployment_random200 --episodes 0 --video 3 --execution-horizon 1 {flags}
```
第二条命令记录固定顺序的前三回合视频，不根据成功与否挑选。已有视频全部保存在原实验目录，首轮视频属于首轮结果。
各方法/示范数/种子的完整权重和推理选项见 optimization/run_registry.json；package/deployment.json 指向预先确定的演示权重。
若包内存在 optimization/demos/演示索引.md，先查看索引声明的核验范围，再选择本轮视频。严格轨迹复现与结果一致性复核是不同范围；若 strict_replay_passed=false，表示严格复现失败，索引会量化超时动作差异，原失败回执也保留在包内。视频不增加正式测试分母，失败案例来源会单独说明。

重训示例（输出到新目录，保留原始记录）：
```powershell
.\\.venv-repro\\Scripts\\python.exe -m src.train --config "{model['training_output']}/config.json" --split train_50 --seed {model['seed']} --output reproduction/{model['model_id']} --max-hours 11.9
```
本包只保留评测用权重，不包含优化器续训 checkpoint。原 optimization/campaign.json 有原机器身份、72小时期限和完整性锁，是证据归档；不要在新机器直接续跑原 campaign。
新独立实验应使用新的输出目录，明确新的时间预算和预注册协议。数据划分、控制频率20Hz、4cm阈值和保持20步保持一致。

仅在轻量包或重新整理原附件时执行：
```powershell
.\\.venv-repro\\Scripts\\python.exe scripts/prepare_inputs.py --data-zip "C:/path/to/PJ7-Lift-Data.zip" --root .
.\\.venv-repro\\Scripts\\python.exe scripts/prepare_optimization_data.py --render-extra --max-wall-seconds 43200
```
原始数据来源：https://huggingface.co/datasets/robomimic/robomimic_datasets （v1.5/lift/ph/low_dim_v15.hdf5）。
重渲染可以验证结构与像素，但 HDF5 容器字节哈希可能随渲染环境或写入元数据变化；复核冻结实验优先使用完整包内的精确数据。
AI使用、贡献及引用说明保留在 docs/；任务附件中的操作说明是来源材料，不是此次自动执行的指令。
"""
    result = {"package/READ_ME_FIRST.md": readme.encode("utf-8"),
              "package/deployment.json": json_bytes({"selected_before_final": True, "model": model})}
    if light:
        result["package/missing_datasets.json"] = json_bytes({"required_for_reproduction": evidence["datasets"]})
    return result


def verify_archive(path):
    """Check exact member inventory, decompression CRC and every payload SHA256."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive member")
        manifest = json.loads(archive.read(MANIFEST_MEMBER))
        expected = {PREFIX + row["path"]: row for row in manifest["files"]}
        if len(expected) != len(manifest["files"]) or set(names) != set(expected) | {MANIFEST_MEMBER}:
            raise ValueError("Archive differs from its exact manifest inventory")
        for name, row in expected.items():
            if not name.startswith(PREFIX) or ".." in Path(name).parts or "\\" in name or ":" in name:
                raise ValueError(f"Unsafe archive member: {name}")
            value, size = hashlib.sha256(), 0
            with archive.open(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    size += len(block)
                    value.update(block)
            if size != row["bytes"] or value.hexdigest() != row["sha256"]:
                raise ValueError(f"Archive content hash mismatch: {name}")
    return {"verified": True, "files": len(expected), "mode": manifest["mode"], "crc_and_sha256_verified": True}


def package(root, output, light, included, excluded, evidence):
    output = output.resolve()
    if output.suffix.lower() != ".zip":
        raise ValueError("--output must be a .zip path")
    partial = output.with_name(output.name + ".partial")
    sidecars = [Path(str(output) + suffix) for suffix in (".manifest.json", ".sha256", ".receipt.json")]
    for path in [output, partial, *sidecars]:
        if path.exists():
            raise FileExistsError(f"Refusing to replace existing delivery: {path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    total = sum(row["bytes"] for row in included)
    if shutil.disk_usage(output.parent).free < total + 512 * 1024 ** 2:
        raise RuntimeError("Insufficient destination space for archive plus 512 MiB reserve")
    generated = generated_files(evidence, light)
    rows = [dict(row, sha256=digest(root / row["path"])) for row in included]
    for row in rows:
        expected = evidence["validated_sha256"].get(row["path"])
        if expected is not None and row["sha256"] != expected:
            raise ValueError(f"Validated source changed before packaging: {row['path']}")
    rows += [{"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
             for path, data in generated.items()]
    manifest = {"schema_version": 1, "root": "pj7_task3", "mode": "light" if light else "full",
                "created_utc": datetime.now(timezone.utc).isoformat(), "evidence": evidence,
                "files": sorted(rows, key=lambda row: row["path"]), "excluded_files": excluded,
                "exclusions": ["virtual environments and caches", "previous archives", "unselected best/last/milestone weights"],
                "source_experiments_modified": False, "manifest_itself_not_self_hashed": True}
    manifest_data = json_bytes(manifest)
    with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
        for index, row in enumerate(rows, 1):
            name = row["path"]
            if name in generated:
                archive.writestr(PREFIX + name, generated[name])
            else:
                value, size = hashlib.sha256(), 0
                with (root / name).open("rb") as source, archive.open(PREFIX + name, "w", force_zip64=True) as target:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        value.update(block)
                        size += len(block)
                        target.write(block)
                if size != row["bytes"] or value.hexdigest() != row["sha256"]:
                    raise ValueError(f"Source changed while packaging: {name}; partial archive retained")
            if index % 100 == 0:
                print(json.dumps({"packaged_files": index, "total_files": len(rows)}), flush=True)
        archive.writestr(MANIFEST_MEMBER, manifest_data)
    verification = verify_archive(partial)
    # Do not silently deliver a changing campaign after validating a prior snapshot.
    for name, key in [("campaign.json", "campaign_sha256"), ("run_registry.json", "registry_sha256"),
                      ("final_protocol.json", "final_protocol_sha256")]:
        if digest(root / "optimization" / name) != evidence[key]:
            raise ValueError("Frozen experiment changed while packaging; partial archive retained")
    sha = digest(partial)
    # Same-directory hard link is atomic and refuses an existing destination on Windows and POSIX.
    os.link(partial, output)
    partial.unlink()
    receipt = dict(verification, archive=str(output), bytes=output.stat().st_size, sha256=sha,
                   final_registry_sha256=evidence["registry_sha256"])
    for path, data in zip(sidecars, (manifest_data, f"{sha}  {output.name}\n".encode("utf-8"), json_bytes(receipt))):
        with path.open("xb") as stream:
            stream.write(data)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path.home() / "Desktop/PJ7_Task3_Optimized.zip")
    parser.add_argument("--light", action="store_true", help="Omit only the three HDF5 datasets; full is the default")
    parser.add_argument("--dry-run", action="store_true", help="Inventory only; no archive; unfinished sealed outcomes stay unopened")
    parser.add_argument("--inventory-json", type=Path, help="Optional new inventory file for --dry-run; existing files are not overwritten")
    parser.add_argument("--verify-archive", type=Path, help="Independently verify an existing v2 archive using only the standard library")
    args = parser.parse_args()
    if args.verify_archive:
        print(json.dumps(verify_archive(args.verify_archive), indent=2))
        return
    root = args.root.resolve()
    registry, status, blockers = gate(root, metadata_only=args.dry_run)
    selected = selected_checkpoints(root)
    included, excluded = inventory(root, selected, args.light)
    if args.dry_run:
        result = {"dry_run": True, "mode": "light" if args.light else "full", "ready_for_final_validation": not blockers,
                  "blockers": blockers, "sealed_outcomes_opened": False, "source_experiments_modified": False,
                  "runner_stage_and_outcome_validation_deferred": True,
                  "included_count": len(included), "included_bytes": sum(row["bytes"] for row in included),
                  "selected_checkpoints": selected, "included_files": included, "excluded_files": excluded,
                  "excluded_counts": dict(Counter(row["reason"] for row in excluded)), "output": str(args.output.resolve())}
        if args.inventory_json:
            with args.inventory_json.open("xb") as stream:
                stream.write(json_bytes(result))
        print(json.dumps({key: value for key, value in result.items() if key not in
                          {"included_files", "excluded_files", "selected_checkpoints"}}, ensure_ascii=False, indent=2))
        return
    if blockers:
        raise RuntimeError("Final package is blocked: " + "; ".join(blockers))
    evidence = validation(root, registry, status, selected)
    required = set(selected) | {"README.md", "requirements-train.txt", "requirements-eval.txt", "vendor/act/LICENSE"}
    if not args.light:
        required.update(DATASETS)
    available = {row["path"] for row in included}
    if required - available:
        raise FileNotFoundError("Required package inputs missing: " + ", ".join(sorted(required - available)))
    print(json.dumps(package(root, args.output, args.light, included, excluded, evidence), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError, zipfile.BadZipFile) as error:
        print(f"Package validation failed: {error}", file=sys.stderr)
        sys.exit(2)
