"""Isolated Panda Push-T pilot. Physics and arm control run in robosuite/MuJoCo."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "win32" else "egl")

import cv2
import mujoco
import numpy as np
import robosuite as suite
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.grippers import GripperModel, register_gripper
from robosuite.models.objects import MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
TABLE_Z = 0.80
TIP_Z = TABLE_Z + 0.016
CENTER = np.array([0.0, 0.0])
SCALE = 0.46 / 512
GOAL_YAW = -np.pi / 4
ARM_HZ = 20
POLICY_HZ = 10
FRAME_SIZES = {"standard": (884, 548), "dual": (964, 600)}
PUSH_DIR = Rotation.from_euler("z", GOAL_YAW).apply([0.0, -1.0, 0.0])[:2]
PIECES = (
    np.array([[-60, 0], [60, 0], [60, -30], [-60, -30]], dtype=float) * SCALE,
    np.array([[-15, -30], [15, -30], [15, -120], [-15, -120]], dtype=float) * SCALE,
)
GOAL_AREA = (120 * 30 + 30 * 90) * SCALE**2


def xy_to_board(xy):
    return np.asarray([256, 256]) + (np.asarray(xy) - CENTER) * [1 / SCALE, -1 / SCALE]


def board_to_xy(uv):
    return CENTER + (np.asarray(uv) - 256) * [SCALE, -SCALE]


def xml_vec(values):
    return " ".join(str(float(v)) for v in values)


def tee_pieces(xy, rotation):
    return [rect @ rotation[:2, :2].T + xy for rect in PIECES]


def measured_coverage(block, goal):
    # OpenCV uses absolute tolerances. At metre scale, a small intersection can
    # be classified as containment. Use the policy's pixel scale for geometry.
    block_pixels = [np.float32(xy_to_board(polygon)) for polygon in block]
    goal_pixels = [np.float32(xy_to_board(polygon)) for polygon in goal]
    return float(np.clip(sum(
        cv2.intersectConvexConvex(np.float32(a), np.float32(b))[0]
        for a in block_pixels for b in goal_pixels
    ) / (GOAL_AREA / SCALE**2), 0, 1))


@register_gripper
class PJ7PushTool(GripperModel):
    def __init__(self, idn=0):
        super().__init__(str(ROOT / "robosuite_assets/panda_push_tool.xml"), idn=idn)

    def format_action(self, action):
        return action

    @property
    def init_qpos(self):
        return None


@dataclass(frozen=True)
class Scene:
    block_xy: tuple
    yaw: float
    pusher_xy: tuple


def scene_for(seed, scripted=False):
    if scripted:
        block_xy = CENTER - 0.11 * PUSH_DIR
        return Scene(tuple(block_xy), GOAL_YAW, tuple(block_xy - 0.05 * PUSH_DIR))
    rng = np.random.default_rng(seed)
    pusher = tuple(board_to_xy([248, 414]))
    for _ in range(100):
        block = board_to_xy(rng.uniform([150, 151], [350, 338]))
        yaw = rng.uniform(-np.pi, np.pi)
        rotation = Rotation.from_euler("z", yaw).as_matrix()
        if all(cv2.pointPolygonTest(np.float32(p), pusher, True) < -.026
               for p in tee_pieces(block, rotation)):
            return Scene(tuple(block), yaw, pusher)
    raise RuntimeError(f"Could not sample a clear starting pose for seed {seed}")


class PJ7PandaPushT(ManipulationEnv):
    """Custom tabletop task, registered via robosuite's normal environment metaclass."""
    def __init__(self, *, offscreen=False, success_coverage=.85, view="standard",
                 tool="pusher", **kwargs):
        controller = load_composite_controller_config(robot="Panda")
        arm = controller["body_parts"]["right"]
        arm.update(input_ref_frame="world", output_max=[.05, .05, .05, .5, .5, .5],
                   output_min=[-.05, -.05, -.05, -.5, -.5, -.5], kp=280)
        self.scene = scene_for(0)
        self.success_coverage = success_coverage
        self.view = view
        self.tool = tool
        self.contact_substep_samples = 0
        super().__init__(
            robots="Panda", controller_configs=controller,
            gripper_types="PandaGripper" if tool == "fingers" else "PJ7PushTool",
            initialization_noise=None, has_renderer=False, has_offscreen_renderer=offscreen,
            use_camera_obs=False, hard_reset=False, ignore_done=True, lite_physics=False,
            control_freq=ARM_HZ, **kwargs,
        )
        gripper_rotation = Rotation.from_quat(self.robots[0].gripper["right"].rotation_offset)
        self.down = Rotation.from_euler("x", np.pi).as_matrix() @ gripper_rotation.as_matrix()
        self.finger_heading = float(np.arctan2(self.down[1, 0], self.down[0, 0]))

    def _load_model(self):
        super()._load_model()
        length = 0.74
        self.robots[0].robot_model.set_base_xpos(
            self.robots[0].robot_model.base_xpos_offset["table"](length)
        )
        if self.tool == "fingers":
            for geom in self.robots[0].gripper["right"].worldbody.iter("geom"):
                if "finger" in geom.get("name", "") and geom.get("group") == "1":
                    geom.set("rgba", ".12 .25 .85 1")
        arena = TableArena(table_full_size=(length, .74, .05), table_offset=(0, 0, TABLE_Z),
                           table_friction=(.25, .001, .0001))
        arena.set_origin((0, 0, 0))
        arena.worldbody.append(ET.Element("camera", name="pusht_top", mode="fixed",
                              pos="0 0 1.65", xyaxes="1 0 0 0 1 0", fovy="35"))
        # A low perspective view is used only for the on-screen demonstration.
        arena.worldbody.append(ET.Element("camera", name="pusht_view", mode="fixed",
                              pos="1.0 -1.05 1.56",
                              xyaxes="0.66 0.75 0 -0.34 0.30 0.89", fovy="40"))
        if self.view == "dual":
            arena.table_visual.attrib.pop("material", None)
            arena.table_visual.set("rgba", ".96 .965 .94 1")
            for light in arena.worldbody.iter("light"):
                light.set("ambient", ".3 .3 .3")
                light.set("diffuse", ".5 .5 .5")
                light.set("specular", "0 0 0")
            arena.worldbody.append(ET.Element("camera", name="pusht_demo_top", mode="fixed",
                                  pos=".22 .22 1.90",
                                  xyaxes=".707107 -.707107 0 .6624 .6624 -.3493", fovy="26"))
            position = np.array([.60, -.60, 1.35])
            direction = position - np.array([-.03, -.03, TABLE_Z])
            direction /= np.linalg.norm(direction)
            right = np.cross([0, 0, 1], direction)
            right /= np.linalg.norm(right)
            up = np.cross(direction, right)
            arena.worldbody.append(ET.Element("camera", name="pusht_demo_side", mode="fixed",
                                  pos=xml_vec(position), xyaxes=xml_vec([*right, *up]), fovy="32"))
        goal_body = ET.SubElement(arena.worldbody, "body", {
            "name": "pusht_goal", "pos": xml_vec([*CENTER, TABLE_Z + .0006]),
            "quat": xml_vec([np.cos(GOAL_YAW / 2), 0, 0, np.sin(GOAL_YAW / 2)]),
        })
        for i, rect in enumerate(PIECES):
            midpoint = rect.mean(axis=0)
            half_size = np.ptp(rect, axis=0) / 2
            ET.SubElement(goal_body, "geom", name=f"goal_{i}", type="box", contype="0",
                          conaffinity="0", group="1", rgba="0.43 0.88 0.44 1",
                          pos=xml_vec([*midpoint, 0]), size=xml_vec([*half_size, .0005]))
        self.tee = MujocoXMLObject(str(ROOT / "robosuite_assets/tee.xml"), name="tee")
        if self.view == "dual":
            for geom in self.tee.worldbody.iter("geom"):
                geom.set("rgba", ".47 .66 .80 1")
        self.model = ManipulationTask(mujoco_arena=arena,
            mujoco_robots=[self.robots[0].robot_model], mujoco_objects=[self.tee])

    def _setup_references(self):
        super()._setup_references()
        self.tee_id = self.sim.model.body_name2id(self.tee.root_body)
        self.tip_id = self.robots[0].eef_site_id["right"]
        self.tip_collision_ids = {self.sim.model.geom_name2id(name)
                                  for name in self.robots[0].gripper["right"].contact_geoms}
        self.tee_geom_ids = set(self.sim.model.geom_name2id(g) for g in self.tee.contact_geoms)

    def _pre_action(self, action, policy_step=False):
        super()._pre_action(action, policy_step)
        for i in range(self.sim.data.ncon):
            c = self.sim.data.contact[i]
            if (c.geom1 in self.tip_collision_ids and c.geom2 in self.tee_geom_ids
                    or c.geom2 in self.tip_collision_ids and c.geom1 in self.tee_geom_ids):
                self.contact_substep_samples += 1
                break

    def _reset_internal(self):
        super()._reset_internal()
        a = self.scene.yaw / 2
        self.sim.data.set_joint_qpos(self.tee.joints[0], np.array([
            *self.scene.block_xy, TABLE_Z + .0125, np.cos(a), 0, 0, np.sin(a),
        ]))
        self.contact_substep_samples = 0

    def _check_success(self):
        return self.coverage() >= self.success_coverage

    def reward(self, action=None):
        # Computed separately at the policy rate and never used to choose ACT actions.
        return 0.0

    def tip_pos(self):
        return self.sim.data.site_xpos[self.tip_id].copy()

    def block_pose(self):
        return self.sim.data.body_xpos[self.tee_id].copy(), self.sim.data.body_xmat[self.tee_id].reshape(3, 3).copy()

    def pieces(self):
        pos, rotation = self.block_pose()
        return tee_pieces(pos[:2], rotation), tee_pieces(CENTER, Rotation.from_euler("z", GOAL_YAW).as_matrix())

    def coverage(self):
        return measured_coverage(*self.pieces())

    def finger_bar_alignment_error(self):
        bar = self.block_pose()[1][:2, 0]
        fingers = self.sim.data.site_xmat[self.tip_id].reshape(3, 3)[:2, 0]
        angle = np.arctan2(bar[1], bar[0]) - np.arctan2(fingers[1], fingers[0])
        return float(np.degrees(abs((angle + np.pi / 2) % np.pi - np.pi / 2)))

    def _move(self, target):
        current = self.tip_pos()
        delta = np.asarray(target) - current
        if not np.isfinite(delta).all():
            raise FloatingPointError("Non-finite arm state or control target")
        # Limit target offset per OSC update. Nothing writes the T pose after reset.
        delta[:2] *= min(1.0, .021 / max(np.linalg.norm(delta[:2]), 1e-10))
        delta[2] = np.clip(delta[2], -.023, .023)
        ori = self.sim.data.site_xmat[self.tip_id].reshape(3, 3)
        target_rotation = self.down
        if self.tool == "fingers":
            bar = self.block_pose()[1][:2, 0]
            bar_yaw = np.arctan2(bar[1], bar[0])
            # Parallel finger directions are equivalent after a half turn.
            # Unwrap from the previous target to keep the selected heading continuous.
            yaw_error = (bar_yaw - self.finger_heading + np.pi / 2) % np.pi - np.pi / 2
            self.finger_heading += yaw_error
            base_yaw = np.arctan2(self.down[1, 0], self.down[0, 0])
            yaw_rotation = Rotation.from_euler("z", self.finger_heading - base_yaw)
            target_rotation = yaw_rotation.as_matrix() @ self.down
        rot_error = Rotation.from_matrix(target_rotation @ ori.T).as_rotvec()
        # A zero gripper command holds Panda's fingers at a fixed opening.
        gripper_action = np.zeros(self.robots[0].gripper["right"].dof)
        action = np.concatenate([delta / .05, np.clip(rot_error / .5, -1, 1), gripper_action])
        self.step(action)

    def reset_scene(self, scene):
        self.scene = scene
        for attempt in range(2 if self.tool == "fingers" else 1):
            self.reset()
            # Try the equivalent half-turn if one wrist heading hits a joint limit.
            self.finger_heading = float(np.arctan2(self.down[1, 0], self.down[0, 0])) + attempt * np.pi
            for _ in range(60):
                self._move([*scene.pusher_xy, TABLE_Z + .11])
            for _ in range(26):
                self._move([*scene.pusher_xy, TIP_Z])
            error = float(np.linalg.norm(self.tip_pos() - [*scene.pusher_xy, TIP_Z]))
            if error <= .020:
                break
        if error > .020:
            raise RuntimeError(f"Cannot place Panda pusher in workspace: tip={self.tip_pos()}, error={error:.4f} m")
        if self.contact_substep_samples:
            raise RuntimeError("The pusher touched the block while placing it at reset")

    def execute_xy(self, xy, max_displacement=None):
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Invalid planar action")
        xy = np.clip(xy, CENTER - .223, CENTER + .223)
        if max_displacement is not None:
            current = self.tip_pos()[:2]
            delta = xy - current
            xy = current + delta * min(1.0, max_displacement / max(np.linalg.norm(delta), 1e-10))
        for _ in range(ARM_HZ // POLICY_HZ):
            self._move([*xy, TIP_Z])
        return xy

    def release_contact(self, xy):
        for _ in range(ARM_HZ // POLICY_HZ):
            self._move([*xy, TIP_Z + .06])

    def projected_rgb(self):
        """RGB projection of live MuJoCo states to the policy's old 512-square convention."""
        canvas = np.full((512, 512, 3), 255, dtype=np.uint8)
        cv2.rectangle(canvas, (5, 5), (506, 506), (211, 211, 211), 4)
        block, goal = self.pieces()
        for polygons, color in ((goal, (144, 238, 144)), (block, (119, 136, 153))):
            for pts in polygons:
                cv2.fillConvexPoly(canvas, np.rint(xy_to_board(pts)).astype(np.int32), color)
            if polygons is block:
                for pts in polygons:
                    cv2.polylines(canvas, [np.rint(xy_to_board(pts)).astype(np.int32)], True, (40, 42, 50), 2)
        pos = np.rint(xy_to_board(self.tip_pos()[:2])).astype(int)
        cv2.circle(canvas, tuple(pos), 15, (65, 105, 225), -1)
        cv2.circle(canvas, tuple(pos), 15, (40, 42, 50), 2)
        return cv2.resize(canvas, (96, 96), interpolation=cv2.INTER_LINEAR)

    def camera(self, camera_name="pusht_view", width=640, height=480):
        return np.ascontiguousarray(self.sim.render(
            camera_name=camera_name, width=width, height=height)[::-1])
