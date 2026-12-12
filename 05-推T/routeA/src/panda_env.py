"""Calibrated Panda MuJoCo Push-T environment wrapping PJ7_Task5 physics and geometry."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Literal

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
BASELINE_SRC = next(
    (p for p in (ROOT.parent / "source", ROOT / "source", ROOT.parent / "PJ7_Task5" / "code" / "source") if p.exists()),
    ROOT.parent / "source",
)
if str(BASELINE_SRC) not in sys.path:
    sys.path.insert(0, str(BASELINE_SRC))

import robosuite_pusht as rp  # noqa: E402


SERVO_PRESETS = {
    "original": {"arm_hz": 20, "kp": 280, "damping_ratio": 1.0, "delta_cap": 0.021, "lead": 0.0},
    "calibrated": {"arm_hz": 50, "kp": 1000, "damping_ratio": 0.95, "delta_cap": 0.045, "lead": 0.40},
}


class CalibratedPandaPushT(rp.PJ7PandaPushT):
    """Panda Push-T with switchable visual projection alignment and OSC servo calibration."""

    def __init__(
        self,
        *,
        offscreen: bool = False,
        success_coverage: float = 0.90,
        view: str = "dual",
        proj_mode: Literal["original", "aligned"] = "aligned",
        servo_mode: Literal["original", "calibrated"] = "calibrated",
        **kwargs,
    ) -> None:
        self.proj_mode = proj_mode
        self.servo_mode = servo_mode
        preset = SERVO_PRESETS[servo_mode]
        self._arm_hz = int(preset["arm_hz"])
        self._delta_cap = float(preset["delta_cap"])
        self._lead = float(preset["lead"])

        controller = rp.load_composite_controller_config(robot="Panda")
        arm = controller["body_parts"]["right"]
        arm.update(
            input_ref_frame="world",
            output_max=[0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
            output_min=[-0.05, -0.05, -0.05, -0.5, -0.5, -0.5],
            kp=preset["kp"],
            damping_ratio=preset["damping_ratio"],
        )

        self.scene = rp.scene_for(0)
        self.success_coverage = success_coverage
        self.view = view
        self.tool = "pusher"
        self.contact_substep_samples = 0

        rp.ManipulationEnv.__init__(
            self,
            robots="Panda",
            controller_configs=controller,
            gripper_types="PJ7PushTool",
            initialization_noise=None,
            has_renderer=False,
            has_offscreen_renderer=offscreen,
            use_camera_obs=False,
            hard_reset=False,
            ignore_done=True,
            lite_physics=False,
            control_freq=self._arm_hz,
            **kwargs,
        )
        gripper_rotation = Rotation.from_quat(self.robots[0].gripper["right"].rotation_offset)
        self.down = Rotation.from_euler("x", np.pi).as_matrix() @ gripper_rotation.as_matrix()
        self.finger_heading = float(np.arctan2(self.down[1, 0], self.down[0, 0]))

    def _move_with_cap(self, target, xy_cap: float) -> None:
        current = self.tip_pos()
        delta = np.asarray(target, dtype=float) - current
        if not np.isfinite(delta).all():
            raise FloatingPointError("Non-finite arm state or control target")
        delta[:2] *= min(1.0, xy_cap / max(float(np.linalg.norm(delta[:2])), 1e-10))
        delta[2] = float(np.clip(delta[2], -0.023, 0.023))
        ori = self.sim.data.site_xmat[self.tip_id].reshape(3, 3)
        rot_error = Rotation.from_matrix(self.down @ ori.T).as_rotvec()
        gripper_action = np.zeros(self.robots[0].gripper["right"].dof)
        action = np.concatenate([delta / 0.05, np.clip(rot_error / 0.5, -1.0, 1.0), gripper_action])
        self.step(action)

    def reset_scene(self, scene) -> None:
        self.scene = scene
        self.reset()
        # Scale reset steps with control frequency so settling time stays ~4.3s
        approach_steps = int(round(3.0 * self._arm_hz))
        descend_steps = int(round(1.3 * self._arm_hz))
        for _ in range(approach_steps):
            self._move_with_cap([*scene.pusher_xy, rp.TABLE_Z + 0.11], xy_cap=0.021)
        for _ in range(descend_steps):
            self._move_with_cap([*scene.pusher_xy, rp.TIP_Z], xy_cap=0.021)
        error = float(np.linalg.norm(self.tip_pos() - [*scene.pusher_xy, rp.TIP_Z]))
        if error > 0.020:
            raise RuntimeError(f"Cannot place Panda pusher in workspace: tip={self.tip_pos()}, error={error:.4f} m")
        if self.contact_substep_samples:
            raise RuntimeError("The pusher touched the block while placing it at reset")

    def execute_xy(self, xy, max_displacement=None):
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Invalid planar action")
        xy = np.clip(xy, rp.CENTER - 0.223, rp.CENTER + 0.223)
        if max_displacement is not None:
            current = self.tip_pos()[:2]
            delta = xy - current
            xy = current + delta * min(1.0, max_displacement / max(float(np.linalg.norm(delta)), 1e-10))
        substeps = self._arm_hz // rp.POLICY_HZ
        for _ in range(substeps):
            if self._lead > 0.0:
                cur_xy = self.tip_pos()[:2]
                cmd_xy = np.clip(xy + self._lead * (xy - cur_xy), rp.CENTER - 0.223, rp.CENTER + 0.223)
            else:
                cmd_xy = xy
            self._move_with_cap([*cmd_xy, rp.TIP_Z], xy_cap=self._delta_cap)
        return xy

    def _projected_canvas_512(self) -> np.ndarray:
        canvas = np.full((512, 512, 3), 255, dtype=np.uint8)
        cv2.rectangle(canvas, (5, 5), (506, 506), (233, 233, 233), 6)
        block, goal = self.pieces()
        for pts in goal:
            cv2.fillConvexPoly(canvas, np.rint(rp.xy_to_board(pts)).astype(np.int32), (144, 238, 144))
        for pts in block:
            cv2.fillConvexPoly(canvas, np.rint(rp.xy_to_board(pts)).astype(np.int32), (143, 163, 184))
        for pts in block:
            cv2.polylines(canvas, [np.rint(rp.xy_to_board(pts)).astype(np.int32)], True, (119, 136, 153), 2)
        pos = np.rint(rp.xy_to_board(self.tip_pos()[:2])).astype(int)
        cv2.circle(canvas, tuple(pos), 15, (78, 126, 255), -1)
        cv2.circle(canvas, tuple(pos), 15, (65, 105, 225), 2)
        return canvas

    def projected_rgb(self) -> np.ndarray:
        if self.proj_mode == "original":
            return super().projected_rgb()
        return cv2.resize(self._projected_canvas_512(), (96, 96), interpolation=cv2.INTER_AREA)

    def projected_dual_rgb(self) -> np.ndarray:
        from src.data import extract_dual_views

        if self.proj_mode == "original":
            full = cv2.resize(super().projected_rgb(), (512, 512), interpolation=cv2.INTER_LINEAR)
        else:
            full = self._projected_canvas_512()
        return extract_dual_views(full)
