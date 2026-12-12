"""Closed-loop Lift checkpoint handoff; fixed stored states, no expert action replay."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def get_policy_obs(env, camera_names, image_size):
    """Use exactly the image transform used by build_image_dataset.py."""
    obs = env._get_observations(force_update=True)
    for camera in camera_names:
        rendered = env.sim.render(width=image_size, height=image_size, camera_name=camera)
        obs[camera + "_image"] = np.ascontiguousarray(rendered[::-1])
    return obs


def reset_to_demo(env, demo, state_keys, camera_names, image_size):
    # Mirrors robomimic v0.5 EnvRobosuite.reset_to and the supplied data renderer.
    ep_meta = demo.attrs.get("ep_meta")
    env.set_ep_meta(json.loads(decode(ep_meta)) if ep_meta is not None else {})
    env.reset()
    env.reset_from_xml_string(env.edit_model_xml(decode(demo.attrs["model_file"])))
    env.sim.reset()
    env.sim.set_state_from_flattened(demo["states"][0])
    env.sim.forward()
    for key in state_keys:
        if key in env.observation_names:
            env.modify_observable(observable_name=key, attribute="active", modifier=True)
    obs = get_policy_obs(env, camera_names, image_size)
    errors = {}
    for key in state_keys:
        actual = np.asarray(obs[key])
        expected = demo["obs"][key][0]
        if actual.shape != expected.shape:
            raise ValueError(f"Reset observation shape mismatch: {key}: {actual.shape} != {expected.shape}")
        error = float(np.abs(actual - expected).max())
        if not math.isfinite(error) or error > 1e-5:
            raise RuntimeError(f"Fixed-state reset mismatch for {key}: max_abs_error={error}")
        errors[key] = error
    return obs, errors


def summarize(rows, planned_count, complete):
    successful = [row["completion_steps"] for row in rows if row["status"] == "success"]
    count = len(rows)
    return {
        "complete": bool(complete), "planned_episodes": planned_count,
        "executed_episodes": count, "successes": len(successful),
        "success_rate": len(successful) / count if count and complete else None,
        "completion_steps_mean_success_only": float(np.mean(successful)) if successful else None,
        "completion_steps_median_success_only": float(np.median(successful)) if successful else None,
        "completion_steps_values_success_only": successful,
        "timeouts": sum(row["status"] == "timeout" for row in rows),
        "failures": sum(row["status"] == "failure" for row in rows),
        "error_episodes": sum(row["status"] == "error" for row in rows),
        "note": "Completion includes consecutive hold duration. Incomplete runs have no success-rate claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=ROOT / "inputs/lift_data/data/processed/lift_ph_image128_90demos.hdf5")
    parser.add_argument("--split-file", type=Path, default=ROOT / "inputs/lift_data/splits/valid.txt")
    parser.add_argument("--episodes", type=int, default=0, help="0 = all IDs, otherwise first N in the fixed split file")
    parser.add_argument("--output", required=True, type=Path, help="A new directory; existing output is never overwritten")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=400)
    parser.add_argument("--height-margin", type=float, default=0.04)
    parser.add_argument("--hold-seconds", type=float, default=1.0)
    parser.add_argument("--execution-horizon", type=int, default=1)
    parser.add_argument("--temporal-ensemble", action="store_true")
    parser.add_argument("--temporal-coeff", type=float, default=0.01)
    parser.add_argument("--video", action="store_true", help="Save every episode as a double-camera MP4 using OpenCV")
    parser.add_argument("--gl", choices=["glfw", "egl", "osmesa"], default="glfw" if os.name == "nt" else "egl")
    args = parser.parse_args()
    if args.episodes < 0 or args.horizon < 1 or args.hold_seconds <= 0 or args.height_margin <= 0:
        parser.error("episodes >= 0, horizon >= 1, hold-seconds > 0 and height-margin > 0 are required")
    os.environ["MUJOCO_GL"] = args.gl
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import robosuite as suite
    from src.policy import ACTPolicy

    if suite.__version__ != "1.5.1":
        raise RuntimeError(f"Use the dataset runtime robosuite==1.5.1; found {suite.__version__}")
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    policy = ACTPolicy(args.checkpoint, device=args.device,
                       execution_horizon=args.execution_horizon,
                       temporal_ensemble=args.temporal_ensemble,
                       temporal_coeff=args.temporal_coeff)
    cameras = policy.config["camera_names"]
    state_keys = policy.config.get("state_keys", ["robot0_joint_pos", "robot0_gripper_qpos"])
    image_size = int(policy.config.get("image_size", 128))
    ids = [line.strip() for line in args.split_file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Split IDs must be nonempty and unique")
    if args.episodes > len(ids):
        raise ValueError("--episodes exceeds the split size")
    ids = ids[:args.episodes] if args.episodes else ids
    args.output.mkdir(parents=True, exist_ok=False)
    env, writer = None, None
    rows, traces = [], []
    started = time.perf_counter()
    report = {"complete": False}
    try:
        with h5py.File(args.dataset, "r") as dataset:
            metadata = json.loads(decode(dataset["data"].attrs["env_args"]))
            if metadata["env_name"] != "Lift":
                raise ValueError("This script is specifically for Lift")
            kwargs = dict(metadata["env_kwargs"])
            # Camera render pixels are explicitly fetched below, rather than relying on a global image convention.
            kwargs.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
                          camera_names=cameras, camera_heights=image_size, camera_widths=image_size,
                          camera_depths=False, horizon=args.horizon, ignore_done=True)
            control_freq = float(kwargs["control_freq"])
            hold_steps = int(math.ceil(args.hold_seconds * control_freq))
            initial_states = []
            for demo_id in ids:
                demo = dataset["data"][demo_id]
                initial_states.append({"demo_id": demo_id, "state_index": 0,
                    "state_sha256": hashlib.sha256(demo["states"][0].tobytes()).hexdigest(),
                    "model_xml_sha256": hashlib.sha256(decode(demo.attrs["model_file"]).encode("utf-8")).hexdigest()})
            protocol = {
                "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256(args.checkpoint),
                "dataset": str(args.dataset.resolve()), "dataset_sha256": sha256(args.dataset),
                "split_file": str(args.split_file.resolve()), "split_sha256": sha256(args.split_file),
                "selected_ids": ids, "initial_states": initial_states, "seed": args.seed,
                "env_args_original": metadata, "env_kwargs_effective": kwargs,
                "success_condition": "cube center z > table surface z + margin, for consecutive hold_steps after actions",
                "height_margin_m": args.height_margin, "hold_seconds_requested": args.hold_seconds,
                "hold_steps": hold_steps, "control_freq_hz": control_freq, "horizon": args.horizon,
                "completion_steps": "1-based action count at the end of the sustained-success interval; successful episodes only",
                "execution_horizon": args.execution_horizon, "temporal_ensemble": args.temporal_ensemble,
                "temporal_coeff": args.temporal_coeff, "image_convention": "np.ascontiguousarray(sim.render(...)[::-1])",
                "packages": {name: importlib.metadata.version(name) for name in ["torch", "torchvision", "robosuite", "mujoco", "numpy", "h5py"]},
                "gl": args.gl, "gl_effective_after_robosuite_import": os.environ.get("MUJOCO_GL"),
                "purpose": "development" if args.split_file.stem == "valid" else "declared split evaluation",
            }
            # Persist all decisions before the first rollout.
            write_json(args.output / "protocol.json", protocol)
            env = suite.make(env_name=metadata["env_name"], **kwargs)
            low, high = env.action_spec
            if len(low) != 7:
                raise ValueError(f"Expected 7D OSC_POSE action, got {len(low)}")
            for episode_index, demo_id in enumerate(ids):
                policy.reset()
                row = {"episode": episode_index, "demo_id": demo_id, "status": "error", "steps": 0,
                       "completion_steps": None, "first_height_success_step": None,
                       "max_consecutive_success_steps": 0, "max_cube_height_above_table_m": None}
                rows.append(row)
                obs, reset_errors = reset_to_demo(env, dataset["data"][demo_id], state_keys, cameras, image_size)
                row["reset_max_abs_errors"] = reset_errors
                table_height = float(env.model.mujoco_arena.table_offset[2])
                row["table_height_m"] = table_height
                if args.video:
                    import cv2
                    writer = cv2.VideoWriter(str(args.output / f"{episode_index:03d}_{demo_id}.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"), control_freq, (image_size * len(cameras), image_size))
                    if not writer.isOpened():
                        raise RuntimeError("OpenCV cannot open MP4 encoder; retry without --video or install a working codec")
                    frame = np.concatenate([obs[camera + "_image"] for camera in cameras], axis=1)
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                streak = 0
                for step in range(1, args.horizon + 1):
                    action = np.asarray(policy.select_action(obs), dtype=np.float64)
                    if action.shape != low.shape or not np.isfinite(action).all():
                        row.update(status="failure", failure_reason="invalid_policy_action")
                        break
                    action = np.clip(action, low, high)
                    _, reward, done, _ = env.step(action)
                    obs = get_policy_obs(env, cameras, image_size)
                    height = float(env.sim.data.body_xpos[env.cube_body_id][2]) - table_height
                    row["steps"] = step
                    if not math.isfinite(height) or any(not np.isfinite(obs[key]).all() for key in state_keys):
                        row.update(status="failure", failure_reason="nonfinite_simulation_state")
                        break
                    above = height > args.height_margin
                    streak = streak + 1 if above else 0
                    if above and row["first_height_success_step"] is None:
                        row["first_height_success_step"] = step
                    row["max_consecutive_success_steps"] = max(streak, row["max_consecutive_success_steps"])
                    previous_max = row["max_cube_height_above_table_m"]
                    row["max_cube_height_above_table_m"] = height if previous_max is None else max(height, previous_max)
                    traces.append({"episode": episode_index, "demo_id": demo_id, "step": step,
                        "height_above_table_m": height, "height_success": above, "success_streak": streak,
                        "reward": float(reward), "action": action.tolist()})
                    if writer is not None:
                        frame = np.concatenate([obs[camera + "_image"] for camera in cameras], axis=1)
                        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    if streak >= hold_steps:
                        row.update(status="success", completion_steps=step)
                        break
                    if done:
                        row.update(status="failure", failure_reason="environment_terminated_before_success")
                        break
                else:
                    row["status"] = "timeout"
                if writer is not None:
                    writer.release()
                    writer = None
                write_json(args.output / "episodes.json", rows)
                print(json.dumps(row, ensure_ascii=False), flush=True)
        report = summarize(rows, len(ids), complete=True)
    except Exception as exc:
        report = summarize(rows, len(ids), complete=False)
        report["error"] = repr(exc)
        raise
    finally:
        if writer is not None:
            writer.release()
        report["wall_seconds"] = time.perf_counter() - started
        write_json(args.output / "summary.json", report)
        write_json(args.output / "episodes.json", rows)
        with (args.output / "trajectory.jsonl").open("w", encoding="utf-8") as stream:
            for trace in traces:
                stream.write(json.dumps(trace, ensure_ascii=False, allow_nan=False) + "\n")
        if rows:
            keys = ["episode", "demo_id", "status", "steps", "completion_steps", "first_height_success_step",
                    "max_consecutive_success_steps", "max_cube_height_above_table_m", "failure_reason"]
            with (args.output / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                csv_writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
                csv_writer.writeheader()
                csv_writer.writerows(rows)
        if env is not None:
            env.close()
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
