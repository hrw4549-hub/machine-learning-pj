"""Render frozen formal actions for presentation, never another policy evaluation.

Select the first success and first timeout of the deployment model, in its fixed
formal episode order. No inference or retraining is performed. Every resulting
height and hold streak must match the formal trace at the original 1e-8 tolerance.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
LABEL = "正式测试动作回放；不是额外闭环评测/不增加分母"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def load_module(root, name):
    spec = importlib.util.spec_from_file_location("playback_" + name, root / "scripts" / (name + ".py"))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def first_cases(rows):
    result = []
    for status in ("success", "timeout"):
        match = next((row for row in rows if row["status"] == status), None)
        if match is None:
            raise ValueError(f"Frozen deployment has no {status}; do not invent a case")
        result.append(match)
    return result


def compare_step(expected, height, reward, previous_streak, margin=.04, tolerance=1e-8):
    if not math.isfinite(height) or not math.isfinite(reward):
        raise ValueError("Nonfinite playback state")
    above = height > margin
    streak = previous_streak + 1 if above else 0
    if not math.isclose(height, expected["height_above_table_m"], rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError(f"Height mismatch at step {expected['step']}: {height} != {expected['height_above_table_m']}")
    if not math.isclose(reward, expected["reward"], rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError(f"Reward mismatch at step {expected['step']}")
    if above != expected["height_success"] or streak != expected["success_streak"]:
        raise ValueError(f"Success condition mismatch at step {expected['step']}")
    return streak


def context(root):
    campaign = read(root / "optimization/campaign.json")
    selection = read(root / "optimization/replicate_selection.json")
    registry = read(root / "optimization/run_registry.json")
    status = read(root / "optimization/status.json")
    audit = read(root / "optimization/report/final_verification.json")
    if (not registry.get("complete") or not audit.get("complete") or not audit.get("passed")
            or status.get("active_job") or status["stages"]["final"]["status"] != "complete"):
        raise ValueError("Formal evaluation must be complete and independently verified")
    identity = selection["deployment_model_id"]
    run = next(r for r in registry["runs"] if f"{r['method']}_train{r['demos']}_seed{r['seed']}" == identity)
    formal = root / run["evals"]["newholdout60"]
    protocol = read(formal / "protocol.json")
    rows = read(formal / "episodes.json")
    cases = first_cases(rows)
    job = status["jobs"][f"final_{identity}_holdout60"]
    fingerprints = dict(campaign["execution_source_sha256"])
    fingerprints.update(job["artifact_sha256"])
    fingerprints.update({run["checkpoint"]: run["checkpoint_sha256"],
        campaign["final_dataset"]: protocol["dataset_sha256"], campaign["final_split"]: protocol["split_sha256"]})
    for relative in ("optimization/campaign.json", "optimization/replicate_selection.json", "optimization/run_registry.json",
                     "optimization/final_protocol.json", "optimization/final_results.json"):
        fingerprints[relative] = audit["artifact_sha256"][relative]
    for relative in ("scripts/record_action_playback.py", "optimization/report/final_verification.json"):
        fingerprints[relative] = digest(root / relative)
    check_sources(root, fingerprints)
    traces = [json.loads(line) for line in (formal / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    case_traces = {}
    for case in cases:
        selected = [t for t in traces if t["demo_id"] == case["demo_id"]]
        if len(selected) != case["steps"] or [t["step"] for t in selected] != list(range(1, case["steps"]+1)):
            raise ValueError("Formal case trace incomplete")
        if any(len(t["action"]) != 7 or any(not math.isfinite(a) or not -1 <= a <= 1 for a in t["action"]) for t in selected):
            raise ValueError("Invalid frozen action")
        case_traces[case["demo_id"]] = selected
    plan = {"schema_version": 1, "label_zh": LABEL, "purpose": "presentation_action_playback",
        "new_policy_inference": False, "counts_against_official_test_denominator": False,
        "model_id": identity, "checkpoint": run["checkpoint"], "checkpoint_sha256": run["checkpoint_sha256"],
        "formal_output": formal.relative_to(root).as_posix(), "dataset": campaign["final_dataset"],
        "selection_rule": "First success and first timeout in frozen formal episode order; no alternative case retry",
        "cases": cases, "input_sha256": fingerprints, "deadline_epoch": campaign["deadline_epoch"],
        "minimum_free_bytes": campaign["minimum_free_bytes"], "max_seconds": 600,
        "verification_tolerance": 1e-8, "render_transform": "flipud(sim.render); RGB to BGR for OpenCV"}
    return plan, protocol, case_traces


def check_sources(root, fingerprints):
    for relative, expected in fingerprints.items():
        path = root / relative
        if not path.resolve().is_relative_to(root) or digest(path) != expected:
            raise ValueError(f"Source hash or path mismatch: {relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--preview", action="store_true", help="Render initial frames only; inspect before recording")
    parser.add_argument("--camera", default="frontview")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    if not 128 <= args.width <= 1280 or not 128 <= args.height <= 960:
        parser.error("Display size must be within 128..1280 by 128..960")
    root = args.root.resolve()
    plan, protocol, case_traces = context(root)
    started = time.monotonic()

    def budget():
        if time.time() >= plan["deadline_epoch"]-30 or time.monotonic()-started >= plan["max_seconds"]-30:
            raise TimeoutError("Original global deadline or 10-minute display-playback limit reached")
        if shutil.disk_usage(root).free < plan["minimum_free_bytes"]:
            raise RuntimeError("Insufficient disk reserve")

    budget()
    os.environ["MUJOCO_GL"] = protocol["gl"]
    import cv2
    import h5py
    import numpy as np
    import robosuite as suite
    evaluator = load_module(root, "evaluate")
    verifier = load_module(root, "verify_optimization_evidence")
    runner = load_module(root, "run_optimization")
    random.seed(protocol["seed"])
    np.random.seed(protocol["seed"])
    directory = root / "optimization/presentation_playback"
    output = directory / ("previews" if args.preview else "recordings")
    kwargs = dict(protocol["env_kwargs_effective"])
    # Keep physics, controller and original camera configuration unchanged. Display
    # render calls request a different camera/resolution, never policy observations.
    env, writer = None, None
    receipt = {"schema_version": 1, "complete": False, "passed": False, "label_zh": LABEL,
        "new_policy_inference": False, "counts_against_official_test_denominator": False,
        "cases": [], "input_sha256": plan["input_sha256"], "display_camera": args.camera,
        "width": args.width, "height": args.height, "fps": float(kwargs["control_freq"])}
    with runner.campaign_lock(root / "optimization/.runner.lock"), runner.prevent_system_sleep():
        budget()
        check_sources(root, plan["input_sha256"])
        output.mkdir(parents=True, exist_ok=False)
        write_new(output / "plan.json", plan)
        try:
            env = suite.make(env_name=protocol["env_args_original"]["env_name"], **kwargs)
            receipt["available_cameras"] = list(env.sim.model.camera_names)
            if args.camera not in receipt["available_cameras"]:
                raise ValueError("Requested display camera unavailable")
            low, high = env.action_spec
            with h5py.File(root / plan["dataset"], "r") as dataset:
                for case in plan["cases"][:1] if args.preview else plan["cases"]:
                    budget()
                    identity = case["demo_id"]
                    demo = dataset["data"][identity]
                    expected_initial = next(s for s in protocol["initial_states"] if s["demo_id"] == identity)
                    actual_initial = {"demo_id": identity, "state_index": 0,
                        "state_sha256": hashlib.sha256(demo["states"][0].tobytes()).hexdigest(),
                        "model_xml_sha256": hashlib.sha256(evaluator.decode(demo.attrs["model_file"]).encode()).hexdigest()}
                    if actual_initial != expected_initial:
                        raise ValueError("Initial state/XML differs from formal")
                    _, reset_errors = evaluator.reset_to_demo(env, demo, ["robot0_joint_pos", "robot0_gripper_qpos"], [], 128)
                    def frame(camera):
                        return np.ascontiguousarray(env.sim.render(width=args.width, height=args.height, camera_name=camera)[::-1])
                    if args.preview:
                        for camera in ("frontview", "agentview", "sideview", "birdview"):
                            if camera in receipt["available_cameras"]:
                                image = frame(camera)
                                path = output / (camera + ".png")
                                if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
                                    raise RuntimeError("Preview write failed")
                        receipt["complete"], receipt["passed"] = True, True
                        continue
                    path = output / f"{case['status']}_{identity}_formal_actions_{args.camera}.mp4"
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), kwargs["control_freq"], (args.width,args.height))
                    if not writer.isOpened():
                        raise RuntimeError("Video writer could not open")
                    def video_frame(step, height, streak):
                        image = cv2.cvtColor(frame(args.camera), cv2.COLOR_RGB2BGR)
                        # Clear, embedded disclosure survives detaching the MP4 from its README.
                        cv2.rectangle(image, (0, 0), (args.width, 55), (20, 20, 20), -1)
                        cv2.putText(image, "FORMAL ACTION PLAYBACK - NOT NEW EVALUATION", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .45, (255,255,255), 1, cv2.LINE_AA)
                        cv2.putText(image, f"{identity} | {case['status']} | step {step}/{case['steps']} | h={height:.3f}m | hold={streak}/20", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, .42, (230,230,230), 1, cv2.LINE_AA)
                        writer.write(image)
                    table_height = float(env.model.mujoco_arena.table_offset[2])
                    initial_height = float(env.sim.data.body_xpos[env.cube_body_id][2])-table_height
                    video_frame(0, initial_height, 0)
                    streak, maximum_difference, measured = 0, 0., []
                    for expected in case_traces[identity]:
                        budget()
                        action = np.asarray(expected["action"], dtype=np.float64)
                        if action.shape != low.shape or not np.all((action>=low)&(action<=high)):
                            raise ValueError("Saved action exceeds environment action bounds")
                        _, reward, _, _ = env.step(action)
                        height = float(env.sim.data.body_xpos[env.cube_body_id][2])-table_height
                        streak = compare_step(expected, height, float(reward), streak, protocol["height_margin_m"])
                        maximum_difference = max(maximum_difference, abs(height-expected["height_above_table_m"]))
                        measured.append({"step":expected["step"],"height_above_table_m":height,"success_streak":streak,"reward":float(reward),"action":expected["action"]})
                        video_frame(expected["step"], height, streak)
                    writer.release()
                    writer = None
                    verification = verifier.verify_video(path, case["steps"]+1, args.width,args.height,kwargs["control_freq"])
                    if verification["issues"]:
                        raise ValueError(f"Video verification failed: {verification['issues']}")
                    record = {"demo_id":identity,"formal_status":case["status"],"formal_steps":case["steps"],
                        "initial_state":actual_initial,"reset_max_abs_errors":reset_errors,
                        "maximum_height_absolute_difference":maximum_difference,"verified_steps":len(measured),
                        "all_height_reward_streak_checks_passed":True,"video":path.relative_to(root).as_posix(),
                        "video_sha256":digest(path),"video_verification":verification,"trace":measured}
                    receipt["cases"].append(record)
                    print(json.dumps({k:record[k] for k in ('demo_id','formal_status','verified_steps','maximum_height_absolute_difference','video')},ensure_ascii=False),flush=True)
            check_sources(root, plan["input_sha256"])
            receipt["complete"], receipt["passed"] = True, True
        except BaseException as exc:
            receipt["error"] = repr(exc)
            raise
        finally:
            if writer is not None:
                writer.release()
            if env is not None:
                env.close()
            receipt["wall_seconds"] = time.monotonic()-started
            receipt["artifact_sha256"] = {p.relative_to(root).as_posix():digest(p) for p in output.iterdir() if p.is_file()}
            write_new(output/"verification.json", receipt)
    if not args.preview:
        lines = ["# 正式测试动作回放（展示画面）", "", LABEL + "。", "",
            f"部署模型：`{plan['model_id']}`；按正式测试顺序固定选择首个成功和首个超时回合。",
            "读取正式保存的 7 维动作与原始初态，在相同物理环境中重放；没有重新运行策略。显示相机独立于原策略输入相机，本视频不证明重新推理时逐动作可重复。",
            f"显示相机 `{args.camera}`，{args.width} × {args.height}，20 FPS。每步高度、奖励和持续成功计数均与正式记录按原 1e-8 容差核对；全部视频已完整解码验证。", "",
            "|原正式结果|初态|执行步数|完整动作回放视频|", "|---|---|---:|---|"]
        for row in receipt["cases"]:
            lines.append(f"|{row['formal_status']}|{row['demo_id']}|{row['formal_steps']}|[播放]({Path(row['video']).relative_to('optimization/presentation_playback').as_posix()})|")
        lines += ["", "两段素材用于解释正式实验中的行为。正式成功率以原 1,900 回合为准；这里的选择和回放均不增加样本数。",
            "原策略闭环录像的两个超时回合动作分叉说明仍保留于 ../demos/diagnostics/trajectory_difference_audit_20261110.md；动作回放不替代或消除该限制。", "",
            "证据：[播放核验](recordings/verification.json)、[来源与固定选择](recordings/plan.json)。", ""]
        with (directory/"README_zh.md").open("x",encoding="utf-8") as stream:
            stream.write("\n".join(lines))
    print(json.dumps({"complete":receipt["complete"],"passed":receipt["passed"],"output":str(output),"available_cameras":receipt["available_cameras"]},ensure_ascii=False))


if __name__ == "__main__":
    main()
