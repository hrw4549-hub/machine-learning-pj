"""Freeze fresh Lift resets, then evaluate an ACT checkpoint on that immutable set.

Generate: --generate --count 20 --seed 4242 --purpose development
          --output-manifest random_states/dev_v1/manifest.json
Evaluate: --checkpoint runs/.../best.pt --initial-states-file .../manifest.json
          --output runs/random_eval --video 3
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import h5py
import numpy as np

from evaluate import ROOT, decode, get_policy_obs, sha256, summarize, write_json

sys.path.insert(0, str(ROOT))
DEFAULT_DATASET = ROOT / "inputs/lift_data/data/processed/lift_ph_image128_90demos.hdf5"
STATE_KEYS = ["robot0_joint_pos", "robot0_gripper_qpos"]


def array_hash(value):
    return hashlib.sha256(np.asarray(value, dtype="<f8").tobytes()).hexdigest()


def asset_path(manifest_path, relative):
    """Manifest assets must remain inside their relocatable manifest directory."""
    base = Path(manifest_path).resolve().parent
    target = (base / relative).resolve()
    if base not in target.parents:
        raise ValueError(f"Manifest asset is outside its directory: {relative}")
    return target


def seed_python_numpy(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))


def activate_state(env, keys):
    for key in keys:
        if key in env.observation_names:
            env.modify_observable(observable_name=key, attribute="active", modifier=True)
    return env._get_observations(force_update=True)


def cube_pose(env):
    return {"xyz_m": np.asarray(env.sim.data.body_xpos[env.cube_body_id]).tolist(),
            "quaternion_wxyz": np.asarray(env.sim.data.body_xquat[env.cube_body_id]).tolist()}


def package_versions(names):
    return {name: importlib.metadata.version(name) for name in names}


def generate(args, suite):
    """No demonstrations or policy outcomes are read to choose these states."""
    from robosuite.environments.manipulation.lift import Lift
    if args.output_manifest is None:
        raise ValueError("--generate requires --output-manifest")
    target = args.output_manifest.resolve()
    if target.exists() or (target.parent.exists() and any(target.parent.iterdir())):
        raise FileExistsError("Use a new or empty dedicated manifest directory; frozen states are never overwritten")
    target.parent.mkdir(parents=True, exist_ok=True)
    (target.parent / "models").mkdir()
    with h5py.File(args.dataset, "r") as data:
        metadata = json.loads(decode(data["data"].attrs["env_args"]))
    if metadata["env_name"] != "Lift":
        raise ValueError("Only the supplied Lift environment is supported")
    if int(metadata["env_kwargs"]["control_freq"]) != 20:
        raise ValueError("The frozen protocol requires 20 Hz")
    seeds = np.random.SeedSequence(args.seed).generate_state(args.count, dtype=np.uint32).tolist()
    if len(set(seeds)) != len(seeds):
        raise RuntimeError("Duplicate episode seeds; use a different base seed")
    constructor_has_seed = "seed" in inspect.signature(Lift.__init__).parameters
    reset_has_seed = "seed" in inspect.signature(Lift.reset).parameters
    kwargs = copy.deepcopy(metadata["env_kwargs"])
    kwargs.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                  camera_depths=False, horizon=args.horizon, ignore_done=True)
    manifest = {
        "schema_version": 1, "complete": False, "purpose": args.purpose,
        "initialization_source": "fresh native Lift constructor + reset; no demonstration initial states",
        "base_seed": args.seed, "count": args.count, "source_dataset_sha256": sha256(args.dataset),
        "source_dataset_name": args.dataset.name, "env_args_original": metadata,
        "env_kwargs_generation": kwargs, "packages": package_versions(["robosuite", "mujoco", "numpy", "h5py"]),
        "rng": {"episode_seeds": "numpy.random.SeedSequence(base_seed).generate_state(count, uint32)",
                "constructor_accepts_seed": constructor_has_seed, "reset_accepts_seed": reset_has_seed,
                "method": "random.seed and numpy.random.seed set before each fresh constructor and subsequent reset",
                "robosuite_1_5_1_evidence": "Lift.__init__/reset have no seed parameter; robot.py joint noise and placement_samplers.py use global numpy.random"},
        "sampling": "Native Lift defaults: randomized cube placement/yaw, cube dimensions and robot initialization noise; no widened ranges",
        "success_protocol": {"height_margin_m": 0.04, "hold_steps": 20, "control_freq_hz": 20,
                             "horizon": args.horizon, "completion_steps_include_hold": True,
                             "is_smoke_protocol": args.horizon != 400},
        "states_file": "states.npz", "episodes": [],
    }
    arrays = {}
    partial = target.with_name(target.stem + ".partial.json")
    write_json(partial, manifest)
    for index, episode_seed in enumerate(seeds):
        seed_python_numpy(episode_seed)
        episode_kwargs = copy.deepcopy(kwargs)
        if constructor_has_seed:
            episode_kwargs["seed"] = episode_seed
        env = None
        try:
            env = suite.make(env_name=metadata["env_name"], **episode_kwargs)
            env.reset(seed=episode_seed) if reset_has_seed else env.reset()
            obs = activate_state(env, STATE_KEYS)
            state = np.asarray(env.sim.get_state().flatten(), dtype="<f8")
            if state.ndim != 1 or not np.isfinite(state).all():
                raise RuntimeError("Native reset produced an invalid state")
            key = f"episode_{index:06d}"
            arrays[key] = state
            xml_path = target.parent / "models" / f"{key}.xml"
            xml_path.write_bytes(env.sim.model.get_xml().encode("utf-8"))
            entry = {"id": key, "episode_seed": int(episode_seed), "state_key": key,
                     "state_sha256_float64_le": array_hash(state),
                     "model_xml": f"models/{key}.xml", "model_xml_sha256": sha256(xml_path),
                     "ep_meta": env.get_ep_meta(), "cube_pose": cube_pose(env),
                     "cube_half_size_m": np.asarray(env.cube.size).tolist(),
                     "proprio": {k: np.asarray(obs[k]).tolist() for k in STATE_KEYS}}
            manifest["episodes"].append(entry)
            write_json(partial, manifest)
            print(json.dumps({"generated": key, "seed": episode_seed, "cube": entry["cube_pose"]}), flush=True)
        finally:
            if env is not None:
                env.close()
    np.savez_compressed(target.parent / "states.npz", **arrays)
    manifest["states_file_sha256"] = sha256(target.parent / "states.npz")
    manifest["complete"] = True
    write_json(partial, manifest)
    os.replace(partial, target)
    print(json.dumps({"manifest": str(target), "manifest_sha256": sha256(target), "count": args.count,
                      "purpose": args.purpose}, indent=2), flush=True)


def load_frozen(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or not manifest.get("complete"):
        raise ValueError("Expected a complete schema-version-1 initial-state manifest")
    if manifest.get("purpose") not in {"development", "sealed_holdout"}:
        raise ValueError("Manifest purpose must explicitly identify development or sealed_holdout")
    entries = manifest["episodes"]
    if not entries or manifest["count"] != len(entries) or len({e["id"] for e in entries}) != len(entries):
        raise ValueError("Manifest has empty, duplicate or inconsistent episode entries")
    npz_path = asset_path(manifest_path, manifest["states_file"])
    if sha256(npz_path) != manifest["states_file_sha256"]:
        raise ValueError("Frozen state archive SHA256 mismatch")
    arrays, xmls = {}, {}
    with np.load(npz_path, allow_pickle=False) as stored:
        for entry in entries:
            state = np.asarray(stored[entry["state_key"]], dtype="<f8")
            if state.ndim != 1 or not np.isfinite(state).all() or array_hash(state) != entry["state_sha256_float64_le"]:
                raise ValueError(f"Invalid or modified state: {entry['id']}")
            xml_path = asset_path(manifest_path, entry["model_xml"])
            if sha256(xml_path) != entry["model_xml_sha256"]:
                raise ValueError(f"Modified XML: {entry['id']}")
            arrays[entry["id"]] = state
            xmls[entry["id"]] = xml_path.read_text(encoding="utf-8")
    return manifest, arrays, xmls


def reset_frozen(env, entry, state, xml, state_keys, cameras, image_size):
    seed_python_numpy(entry["episode_seed"])
    env.set_ep_meta(entry.get("ep_meta") or {})
    env.reset()
    env.reset_from_xml_string(env.edit_model_xml(xml))
    env.sim.reset()
    env.sim.set_state_from_flattened(state)
    env.sim.forward()
    activate_state(env, state_keys)
    obs = get_policy_obs(env, cameras, image_size)
    errors = {"state": float(np.max(np.abs(env.sim.get_state().flatten() - state)))}
    for key, expected in entry["proprio"].items():
        errors[key] = float(np.max(np.abs(obs[key] - np.asarray(expected))))
    errors["cube_xyz"] = float(np.max(np.abs(np.asarray(cube_pose(env)["xyz_m"]) - entry["cube_pose"]["xyz_m"])))
    if not all(math.isfinite(value) and value <= 1e-5 for value in errors.values()):
        raise RuntimeError(f"Frozen reset verification failed: {errors}")
    return obs, errors


def safe_numbers(values):
    return [float(v) if math.isfinite(float(v)) else None for v in np.asarray(values).reshape(-1)]


def evaluate(args, suite):
    import torch
    from src.policy import ACTPolicy
    if args.checkpoint is None or args.initial_states_file is None or args.output is None:
        raise ValueError("Evaluation requires --checkpoint, --initial-states-file and --output")
    manifest, states, xmls = load_frozen(args.initial_states_file)
    entries = manifest["episodes"]
    if args.episodes > len(entries):
        raise ValueError("--episodes exceeds manifest count")
    entries = entries[:args.episodes] if args.episodes else entries
    criterion = manifest["success_protocol"]
    if criterion["control_freq_hz"] != 20 or criterion["hold_steps"] != 20 or criterion["height_margin_m"] != 0.04:
        raise ValueError("Required frozen criterion is 20 Hz, 4 cm, 20 consecutive steps")
    for package in ["robosuite", "mujoco"]:
        if importlib.metadata.version(package) != manifest["packages"][package]:
            raise RuntimeError(f"Restore the manifest's {package} version before evaluation")
    seed_python_numpy(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    policy = ACTPolicy(args.checkpoint, device=args.device, execution_horizon=args.execution_horizon,
                       temporal_ensemble=args.temporal_ensemble, temporal_coeff=args.temporal_coeff)
    cameras, state_keys = policy.config["camera_names"], policy.config["state_keys"]
    image_size = int(policy.config.get("image_size", 128))
    metadata = manifest["env_args_original"]
    kwargs = copy.deepcopy(metadata["env_kwargs"])
    kwargs.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
                  camera_names=cameras, camera_heights=image_size, camera_widths=image_size,
                  camera_depths=False, horizon=int(criterion["horizon"]), ignore_done=True)
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {"kind": "LEARNED_POLICY_FROZEN_RANDOM_RESETS", "purpose": manifest["purpose"],
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256(args.checkpoint),
        "initial_states_file": str(args.initial_states_file.resolve()), "manifest_sha256": sha256(args.initial_states_file),
        "source_dataset_sha256": manifest["source_dataset_sha256"], "selected_ids": [e["id"] for e in entries],
        "initial_states": entries, "success_protocol": criterion, "env_args_effective": {"env_name": metadata["env_name"], "env_kwargs": kwargs},
        "policy_seed": args.seed, "execution_horizon": args.execution_horizon,
        "temporal_ensemble": args.temporal_ensemble, "temporal_coeff": args.temporal_coeff,
        "image_convention": "np.ascontiguousarray(sim.render(...)[::-1])", "video_first_n": args.video,
        "packages": package_versions(["torch", "torchvision", "robosuite", "mujoco", "numpy", "h5py"]),
        "gl_requested": args.gl, "gl_effective_after_import": os.environ.get("MUJOCO_GL"),
        "holdout_rule": "sealed_holdout outcomes are for final reporting only, never checkpoint or hyperparameter selection"}
    write_json(args.output / "protocol.json", protocol)
    rows, env, writer, report = [], None, None, {"complete": False}
    started = time.perf_counter()
    try:
        env = suite.make(env_name=metadata["env_name"], **kwargs)
        low, high = env.action_spec
        if len(low) != 7:
            raise ValueError("Expected 7D Lift OSC_POSE actions")
        with (args.output / "trajectory.jsonl").open("w", encoding="utf-8") as stream:
            for index, entry in enumerate(entries):
                row = {"episode": index, "initial_state_id": entry["id"], "episode_seed": entry["episode_seed"],
                       "status": "error", "steps": 0, "completion_steps": None,
                       "first_height_success_step": None, "max_consecutive_success_steps": 0,
                       "max_cube_height_above_table_m": None, "failure_reason": None}
                rows.append(row)
                policy.reset()
                obs, row["reset_max_abs_errors"] = reset_frozen(env, entry, states[entry["id"]], xmls[entry["id"]], state_keys, cameras, image_size)
                table_z = float(env.model.mujoco_arena.table_offset[2])
                if index < args.video:
                    import cv2
                    writer = cv2.VideoWriter(str(args.output / f"{index:03d}_{entry['id']}.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"), 20, (image_size * len(cameras), image_size))
                    if not writer.isOpened():
                        raise RuntimeError("Cannot open MP4 video encoder")
                    writer.write(cv2.cvtColor(np.concatenate([obs[c + "_image"] for c in cameras], axis=1), cv2.COLOR_RGB2BGR))
                streak = 0
                for step in range(1, int(criterion["horizon"]) + 1):
                    try:
                        action = np.asarray(policy.select_action(obs), dtype=np.float64)
                    except FloatingPointError as exc:
                        row.update(status="failure", failure_reason=f"nonfinite_policy_prediction: {exc}")
                        break
                    if action.shape != low.shape or not np.isfinite(action).all():
                        row.update(status="failure", failure_reason="invalid_policy_action")
                        stream.write(json.dumps({"episode": index, "step": step, "invalid_action": safe_numbers(action)}) + "\n")
                        break
                    action = np.clip(action, low, high)
                    _, reward, done, _ = env.step(action)
                    obs = get_policy_obs(env, cameras, image_size)
                    height = float(env.sim.data.body_xpos[env.cube_body_id][2]) - table_z
                    row["steps"] = step
                    finite = math.isfinite(height) and math.isfinite(float(reward)) and all(np.isfinite(obs[k]).all() for k in state_keys)
                    above = finite and height > float(criterion["height_margin_m"])
                    streak = streak + 1 if above else 0
                    trace = {"episode": index, "initial_state_id": entry["id"], "step": step,
                             "action": action.tolist(), "reward": float(reward) if math.isfinite(float(reward)) else None,
                             "height_above_table_m": height if math.isfinite(height) else None,
                             "success_streak": streak, "cube_xyz": safe_numbers(env.sim.data.body_xpos[env.cube_body_id]),
                             "proprio": {k: safe_numbers(obs[k]) for k in state_keys}, "finite": finite}
                    stream.write(json.dumps(trace, allow_nan=False) + "\n")
                    if not finite:
                        row.update(status="failure", failure_reason="nonfinite_simulation_state")
                        break
                    if above and row["first_height_success_step"] is None:
                        row["first_height_success_step"] = step
                    row["max_consecutive_success_steps"] = max(streak, row["max_consecutive_success_steps"])
                    previous = row["max_cube_height_above_table_m"]
                    row["max_cube_height_above_table_m"] = height if previous is None else max(previous, height)
                    if writer is not None:
                        writer.write(cv2.cvtColor(np.concatenate([obs[c + "_image"] for c in cameras], axis=1), cv2.COLOR_RGB2BGR))
                    if streak >= int(criterion["hold_steps"]):
                        row.update(status="success", completion_steps=step)
                        break
                    if done:
                        row.update(status="failure", failure_reason="environment_terminated_before_success")
                        break
                else:
                    row.update(status="timeout", failure_reason="horizon_exhausted")
                if writer is not None:
                    writer.release()
                    writer = None
                stream.flush()
                write_json(args.output / "episodes.json", rows)
                print(json.dumps(row), flush=True)
        report = summarize(rows, len(entries), complete=True)
    except Exception as exc:
        if rows and rows[-1]["status"] == "error":
            rows[-1]["failure_reason"] = repr(exc)
        report = summarize(rows, len(entries), complete=False)
        report["error"] = repr(exc)
        raise
    finally:
        if writer is not None:
            writer.release()
        report.update(wall_seconds=time.perf_counter() - started, purpose=manifest["purpose"],
                      is_smoke_protocol=int(criterion["horizon"]) != 400,
                      manifest_sha256=protocol["manifest_sha256"], checkpoint_sha256=protocol["checkpoint_sha256"])
        write_json(args.output / "summary.json", report)
        write_json(args.output / "episodes.json", rows)
        keys = ["episode", "initial_state_id", "episode_seed", "status", "steps", "completion_steps",
                "first_height_success_step", "max_consecutive_success_steps", "max_cube_height_above_table_m", "failure_reason"]
        with (args.output / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            csv_writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
            csv_writer.writeheader()
            csv_writer.writerows(rows)
        if env is not None:
            env.close()
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Only env_args/provenance used for generation")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42, help="Base generation seed, or policy runtime seed during evaluation")
    parser.add_argument("--purpose", choices=["development", "sealed_holdout"], default="development")
    parser.add_argument("--output-manifest", type=Path)
    parser.add_argument("--horizon", type=int, default=400, help="Generation only: frozen horizon; <400 is a declared smoke protocol")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--initial-states-file", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--episodes", type=int, default=0, help="0=all frozen states; otherwise fixed first N")
    parser.add_argument("--video", nargs="?", type=int, const=1, default=0, help="Record the first N episodes; flag alone records one")
    parser.add_argument("--execution-horizon", type=int, default=1)
    parser.add_argument("--temporal-ensemble", action="store_true")
    parser.add_argument("--temporal-coeff", type=float, default=0.01)
    parser.add_argument("--gl", choices=["glfw", "egl", "osmesa"], default="glfw" if os.name == "nt" else "egl")
    args = parser.parse_args()
    if args.count < 1 or args.horizon < 1 or args.episodes < 0 or args.video < 0 or not 0 <= args.seed < 2**32:
        parser.error("count/horizon must be positive; episodes/video nonnegative; seed a uint32")
    if args.generate and args.purpose == "sealed_holdout" and args.horizon != 400:
        parser.error("Sealed holdout must use the fixed 400-step horizon")
    os.environ["MUJOCO_GL"] = args.gl
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import robosuite as suite
    if suite.__version__ != "1.5.1":
        raise RuntimeError("This workflow is pinned to robosuite==1.5.1")
    generate(args, suite) if args.generate else evaluate(args, suite)


if __name__ == "__main__":
    main()
