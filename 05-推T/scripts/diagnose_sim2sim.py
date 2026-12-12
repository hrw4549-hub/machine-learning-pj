"""Diagnose Sim-to-Sim visual projection gap and Panda OSC tracking lag."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import gymnasium as gym
import gym_pusht  # noqa: F401
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
BASELINE_SRC = next(
    (p for p in (ROOT / "source", ROOT.parent / "PJ7_Task5" / "code" / "source") if p.exists()),
    ROOT / "source",
)
sys.path.insert(0, str(BASELINE_SRC))
import robosuite_pusht as rp  # noqa: E402


def render_gym_pusht_at_pose(agent_xy_board, block_xy_board, block_yaw_rad):
    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        observation_width=96,
        observation_height=96,
        visualization_width=512,
        visualization_height=512,
    ).unwrapped
    env.reset(seed=10000)
    # Set exact state in pymunk (y-down 512x512 in gym-pusht)
    env._set_state([float(agent_xy_board[0]), float(agent_xy_board[1]),
                    float(block_xy_board[0]), float(block_xy_board[1]), float(block_yaw_rad)])
    obs = env._get_obs()
    img96 = obs["pixels"]
    goal_pose = np.array(env.goal_pose, dtype=float)
    env.close()
    return img96, goal_pose


def projected_rgb_from_state(
    tip_xy_world,
    block_xy_world,
    block_rot_mat,
    mode: str = "original",
) -> np.ndarray:
    canvas = np.full((512, 512, 3), 255, dtype=np.uint8)
    block = rp.tee_pieces(block_xy_world, block_rot_mat)
    goal = rp.tee_pieces(rp.CENTER, Rotation.from_euler("z", rp.GOAL_YAW).as_matrix())

    if mode == "original":
        cv2.rectangle(canvas, (5, 5), (506, 506), (211, 211, 211), 4)
        for polygons, color in ((goal, (144, 238, 144)), (block, (119, 136, 153))):
            for pts in polygons:
                cv2.fillConvexPoly(canvas, np.rint(rp.xy_to_board(pts)).astype(np.int32), color)
            if polygons is block:
                for pts in polygons:
                    cv2.polylines(canvas, [np.rint(rp.xy_to_board(pts)).astype(np.int32)], True, (40, 42, 50), 2)
        pos = np.rint(rp.xy_to_board(tip_xy_world)).astype(int)
        cv2.circle(canvas, tuple(pos), 15, (65, 105, 225), -1)
        cv2.circle(canvas, tuple(pos), 15, (40, 42, 50), 2)
        return cv2.resize(canvas, (96, 96), interpolation=cv2.INTER_LINEAR)

    # Aligned mode matching gym-pusht RGB colors, borderless style, and INTER_AREA downsampling
    cv2.rectangle(canvas, (5, 5), (506, 506), (233, 233, 233), 6)
    for pts in goal:
        cv2.fillConvexPoly(canvas, np.rint(rp.xy_to_board(pts)).astype(np.int32), (144, 238, 144))
    for pts in block:
        cv2.fillConvexPoly(canvas, np.rint(rp.xy_to_board(pts)).astype(np.int32), (143, 163, 184))
    for pts in block:
        cv2.polylines(canvas, [np.rint(rp.xy_to_board(pts)).astype(np.int32)], True, (119, 136, 153), 2)
    pos = np.rint(rp.xy_to_board(tip_xy_world)).astype(int)
    cv2.circle(canvas, tuple(pos), 15, (78, 126, 255), -1)
    cv2.circle(canvas, tuple(pos), 15, (65, 105, 225), 2)
    return cv2.resize(canvas, (96, 96), interpolation=cv2.INTER_AREA)


def diagnose_visual():
    # Test across 5 poses on dev seed 10000..10004
    maes_orig, maes_aligned = [], []
    goal_pose_gym = None
    for seed in range(10000, 10005):
        env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array",
                       observation_width=96, observation_height=96,
                       visualization_width=384, visualization_height=384).unwrapped
        obs, info = env.reset(seed=seed)
        goal_pose_gym = list(env.goal_pose)
        agent_board = np.array(info["pos_agent"], dtype=float)
        block_x, block_y, block_angle = [float(v) for v in info["block_pose"]]
        gym_img = obs["pixels"]
        env.close()

        # In gym-pusht, board y goes DOWN, so angle in board coords corresponds to -angle in world XY (y-up)
        tip_world = rp.board_to_xy(agent_board)
        blk_world = rp.board_to_xy([block_x, block_y])
        rot_world = Rotation.from_euler("z", -block_angle).as_matrix()

        orig = projected_rgb_from_state(tip_world, blk_world, rot_world, mode="original")
        aligned = projected_rgb_from_state(tip_world, blk_world, rot_world, mode="aligned")

        maes_orig.append(float(np.abs(gym_img.astype(float) - orig.astype(float)).mean()))
        maes_aligned.append(float(np.abs(gym_img.astype(float) - aligned.astype(float)).mean()))

    return {
        "gym_goal_pose": goal_pose_gym,
        "robosuite_goal_board": rp.xy_to_board(rp.CENTER).tolist() + [float(-rp.GOAL_YAW)],
        "orig_proj_pixel_mae": float(np.mean(maes_orig)),
        "aligned_proj_pixel_mae": float(np.mean(maes_aligned)),
        "per_seed_orig_mae": maes_orig,
        "per_seed_aligned_mae": maes_aligned,
    }


def diagnose_osc():
    # Synthetic square + circle tracking benchmark on Panda (does NOT use any test seeds)
    results = {}
    configs = [
        {"name": "original_20hz_kp280", "arm_hz": 20, "kp": 280, "damping_ratio": 1.0, "delta_cap": 0.021, "lead": 0.0},
        {"name": "calibrated_50hz_kp900", "arm_hz": 50, "kp": 900, "damping_ratio": 1.0, "delta_cap": 0.045, "lead": 0.0},
        {"name": "calibrated_50hz_kp1000_lead04", "arm_hz": 50, "kp": 1000, "damping_ratio": 0.95, "delta_cap": 0.045, "lead": 0.4},
        {"name": "calibrated_50hz_kp1200_lead05", "arm_hz": 50, "kp": 1200, "damping_ratio": 0.95, "delta_cap": 0.048, "lead": 0.5},
    ]
    # Generate 40 policy-rate target steps mimicking Push-T motion (~12mm/step)
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    start_xy = rp.board_to_xy([248, 414])
    waypoints = np.stack([
        start_xy[0] + 0.08 * np.sin(t),
        start_xy[1] + 0.14 * (1 - np.cos(t)) * 0.5,
    ], axis=1)

    for cfg in configs:
        controller = rp.load_composite_controller_config(robot="Panda")
        arm = controller["body_parts"]["right"]
        arm.update(
            input_ref_frame="world",
            output_max=[0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
            output_min=[-0.05, -0.05, -0.05, -0.5, -0.5, -0.5],
            kp=cfg["kp"],
            damping_ratio=cfg["damping_ratio"],
        )
        env = rp.suite.make(
            "PJ7PandaPushT",
            offscreen=False,
            success_coverage=0.90,
            view="standard",
            tool="pusher",
        )
        # Override controller & control_freq cleanly on a fresh instance via robosuite internals:
        env.close()

        class TunedEnv(rp.PJ7PandaPushT):
            def __init__(self, arm_hz, kp_val, damp_val, dcap):
                self._custom_hz = arm_hz
                self._custom_kp = kp_val
                self._custom_damp = damp_val
                self._dcap = dcap
                # Skip PJ7PandaPushT.__init__ controller hardcode by calling ManipulationEnv directly
                ctrl = rp.load_composite_controller_config(robot="Panda")
                ctrl["body_parts"]["right"].update(
                    input_ref_frame="world",
                    output_max=[0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
                    output_min=[-0.05, -0.05, -0.05, -0.5, -0.5, -0.5],
                    kp=kp_val,
                    damping_ratio=damp_val,
                )
                self.scene = rp.scene_for(750000)
                self.success_coverage = 0.90
                self.view = "standard"
                self.tool = "pusher"
                self.contact_substep_samples = 0
                rp.ManipulationEnv.__init__(
                    self,
                    robots="Panda",
                    controller_configs=ctrl,
                    gripper_types="PJ7PushTool",
                    initialization_noise=None,
                    has_renderer=False,
                    has_offscreen_renderer=False,
                    use_camera_obs=False,
                    hard_reset=False,
                    ignore_done=True,
                    lite_physics=False,
                    control_freq=arm_hz,
                )
                grot = Rotation.from_quat(self.robots[0].gripper["right"].rotation_offset)
                self.down = Rotation.from_euler("x", np.pi).as_matrix() @ grot.as_matrix()
                self.finger_heading = float(np.arctan2(self.down[1, 0], self.down[0, 0]))

            def _move_tuned(self, target):
                current = self.tip_pos()
                delta = np.asarray(target) - current
                delta[:2] *= min(1.0, self._dcap / max(np.linalg.norm(delta[:2]), 1e-10))
                delta[2] = np.clip(delta[2], -0.023, 0.023)
                ori = self.sim.data.site_xmat[self.tip_id].reshape(3, 3)
                rot_error = Rotation.from_matrix(self.down @ ori.T).as_rotvec()
                gripper_action = np.zeros(self.robots[0].gripper["right"].dof)
                action = np.concatenate([delta / 0.05, np.clip(rot_error / 0.5, -1, 1), gripper_action])
                self.step(action)

        tenv = TunedEnv(cfg["arm_hz"], cfg["kp"], cfg["damping_ratio"], cfg["delta_cap"])
        tenv.reset_scene(rp.scene_for(750000))
        substeps = cfg["arm_hz"] // 10
        lead = cfg["lead"]
        errs = []
        resp_ratios = []
        z_lifts = []
        for wp in waypoints:
            prev = tenv.tip_pos()[:2]
            for _ in range(substeps):
                cur_sub = tenv.tip_pos()[:2]
                cmd_xy = wp + lead * (wp - cur_sub)
                tenv._move_tuned([cmd_xy[0], cmd_xy[1], rp.TIP_Z])
            cur = tenv.tip_pos()[:2]
            errs.append(float(np.linalg.norm(wp - cur)))
            cmd_d = float(np.linalg.norm(wp - prev))
            act_d = float(np.linalg.norm(cur - prev))
            if cmd_d > 1e-4:
                resp_ratios.append(act_d / cmd_d)
            z_lifts.append(float(abs(tenv.tip_pos()[2] - rp.TIP_Z)))
        tenv.close()
        results[cfg["name"]] = {
            "mean_track_err_mm": float(np.mean(errs) * 1000.0),
            "max_track_err_mm": float(np.max(errs) * 1000.0),
            "mean_step_response_ratio": float(np.mean(resp_ratios)),
            "max_tip_z_dev_mm": float(np.max(z_lifts) * 1000.0),
        }
    return results


def main():
    vis = diagnose_visual()
    osc = diagnose_osc()
    out = {"visual_projection": vis, "osc_tracking": osc}
    out_path = ROOT / "results" / "sim2sim_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
