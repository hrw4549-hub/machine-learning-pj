"""Replay one expert demonstration continuously; NOT a learned-policy result."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import random

import h5py
import numpy as np

from evaluate import ROOT, decode, reset_to_demo, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "inputs/lift_data/data/processed/lift_ph_image128_90demos.hdf5")
    parser.add_argument("--demo", default="demo_0", help="Default: first fixed validation demonstration")
    parser.add_argument("--output", required=True, type=Path, help="New directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--probe-steps", type=int, default=20)
    args = parser.parse_args()
    if args.probe_steps < 1:
        parser.error("--probe-steps must be positive")
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    import robosuite as suite
    if suite.__version__ != "1.5.1":
        raise RuntimeError("Use robosuite==1.5.1 for the supplied Lift data")
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    keys = ["robot0_joint_pos", "robot0_gripper_qpos"]
    report = {"kind": "EXPERT_ACTION_REPLAY_NOT_LEARNED_POLICY", "complete": False,
              "dataset_sha256": sha256(args.dataset), "demo": args.demo, "seed": args.seed,
              "packages": {p: importlib.metadata.version(p) for p in ["robosuite", "mujoco", "numpy", "h5py"]},
              "state_alignment": "Before action[t] compare against states[t]; after action[t] compare against next_obs[t].",
              "rows": []}
    env = None
    try:
        with h5py.File(args.dataset, "r") as dataset:
            demo = dataset["data"][args.demo]
            metadata = json.loads(decode(dataset["data"].attrs["env_args"]))
            kwargs = dict(metadata["env_kwargs"])
            kwargs.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, ignore_done=True)
            report["env_args_effective"] = {"env_name": metadata["env_name"], "env_kwargs": kwargs}
            env = suite.make(env_name=metadata["env_name"], **kwargs)
            obs, report["reset_errors"] = reset_to_demo(env, demo, keys, [], 128)
            low, high = env.action_spec
            table_z = float(env.model.mujoco_arena.table_offset[2])
            report["max_cube_height_above_table_m"] = float(env.sim.data.body_xpos[env.cube_body_id][2]) - table_z
            for t, action in enumerate(demo["actions"]):
                if action.shape != low.shape or not np.isfinite(action).all() or np.any(action < low - 1e-6) or np.any(action > high + 1e-6):
                    raise ValueError(f"Invalid expert action at t={t}")
                state = env.sim.get_state().flatten()
                row = {"t": t, "state_max_abs_error_before": float(np.max(np.abs(state - demo["states"][t]))),
                       "proprio_max_abs_error_before": {k: float(np.max(np.abs(obs[k] - demo["obs"][k][t]))) for k in keys},
                       "gripper_action": float(action[-1])}
                env.step(action)  # No teacher forcing or set_state inside the replay loop.
                obs = env._get_observations(force_update=True)
                row["proprio_max_abs_error_after_vs_next_obs"] = {k: float(np.max(np.abs(obs[k] - demo["next_obs"][k][t]))) for k in keys}
                row["cube_height_above_table_m"] = float(env.sim.data.body_xpos[env.cube_body_id][2]) - table_z
                row["gripper_aperture_m"] = float(np.abs(obs["robot0_gripper_qpos"]).sum())
                report["max_cube_height_above_table_m"] = max(report["max_cube_height_above_table_m"], row["cube_height_above_table_m"])
                report["rows"].append(row)
            report["expert_steps"] = len(report["rows"])
            report["max_state_abs_error"] = max(r["state_max_abs_error_before"] for r in report["rows"])
            report["max_proprio_abs_error"] = max(v for r in report["rows"] for field in ["proprio_max_abs_error_before", "proprio_max_abs_error_after_vs_next_obs"] for v in r[field].values())
            report["ever_exceeded_4cm"] = report["max_cube_height_above_table_m"] > 0.04
            probes = {}
            for sign in [-1.0, 1.0]:
                obs, _ = reset_to_demo(env, demo, keys, [], 128)
                initial = float(np.abs(obs["robot0_gripper_qpos"]).sum())
                action = np.zeros_like(low)
                action[-1] = sign
                for _ in range(args.probe_steps):
                    env.step(action)
                obs = env._get_observations(force_update=True)
                probes[str(sign)] = {"initial_aperture_m": initial, "final_aperture_m": float(np.abs(obs["robot0_gripper_qpos"]).sum())}
            report["gripper_sign_probe"] = {"steps_per_probe": args.probe_steps, "probes": probes,
                "negative_opens_positive_closes_verified": probes["-1.0"]["final_aperture_m"] > probes["1.0"]["final_aperture_m"] + 1e-3}
            report["complete"] = True
            report["note"] = "Diagnostic expert replay only; no learned-policy success rate or sustained-success claim. State drift is measured, not assumed zero."
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        write_json(args.output / "expert_replay.json", report)
        if env is not None:
            env.close()
    print(json.dumps({k: v for k, v in report.items() if k not in ["rows", "env_args_effective"]}, indent=2))


if __name__ == "__main__":
    main()
