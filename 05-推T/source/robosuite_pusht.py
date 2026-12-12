"""Isolated Panda Push-T pilot. Physics and arm control run in robosuite/MuJoCo."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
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


class FrozenACT:
    def __init__(self, device, execution_horizon, pointer_path=None):
        import torch
        sys.path.insert(0, str(ROOT.parent / "act-pusht-main/src"))
        from mini_wam.models.act import ActionPolicy
        torch.set_num_threads(4)
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        pointer_path = ROOT / "current_reference_policy.json" if pointer_path is None else Path(pointer_path)
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        checkpoint = ROOT / pointer["checkpoint"]
        with checkpoint.open("rb") as stream:
            digest = sha256()
            for buf in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(buf)
        self.digest = digest.hexdigest()
        if self.digest != pointer["checkpoint_sha256"]:
            raise ValueError("Selected ACT checkpoint SHA256 mismatch")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        audit = json.loads((ROOT / pointer["audit"]).read_text(encoding="utf-8"))
        metadata = payload["metadata"]
        if (metadata["dataset_fingerprint"] != audit["dataset_fingerprint"]
                or metadata["architecture"] != "act_v1"
                or payload["step"] != pointer["checkpoint_step"]
                or payload["config"]["training"]["seed"] != pointer["seed"]):
            raise ValueError("Checkpoint identity mismatch")
        norm = metadata["normalization"]
        if norm["std_floor"] != audit["training_normalization"]["std_floor"]:
            raise ValueError("Checkpoint normalization floor mismatch")
        for name, prefix in (("agent_position", "position"), ("action", "action")):
            for stat in ("mean", "std"):
                vector = norm[f"{prefix}_{stat}"]
                if len(vector) != 2 or not np.allclose(vector, audit["training_normalization"][name][stat]):
                    raise ValueError("Checkpoint normalization mismatch")
        options = dict(payload["config"]["model"])
        if options.pop("name") != "act":
            raise ValueError("Expected ACT")
        options["pretrained"] = False
        self.model = ActionPolicy(**options)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.to(self.device).eval()
        self.torch = torch
        self.norm = {k: torch.tensor(v, dtype=torch.float32, device=self.device)
                     for k, v in norm.items()}
        self.rgb_mean = torch.tensor([.485, .456, .406], device=self.device)[:, None, None]
        self.rgb_std = torch.tensor([.229, .224, .225], device=self.device)[:, None, None]
        self.horizon = execution_horizon
        if not 1 <= self.horizon <= self.model.chunk_size:
            raise ValueError("Invalid action execution horizon")
        self.queue = deque()
        self.seed, self.step = pointer["seed"], payload["step"]
        self.path = str(checkpoint)
        print(f"ACT seed={self.seed} step={self.step} device={self.device} sha256={self.digest}", flush=True)

    def action(self, env, execution_horizon=None):
        if not self.queue:
            t = self.torch
            img = t.from_numpy(env.projected_rgb()).to(self.device, dtype=t.float32).permute(2, 0, 1)
            img = (img / 255.0 - self.rgb_mean) / self.rgb_std
            pos = t.as_tensor(xy_to_board(env.tip_pos()[:2]), dtype=t.float32, device=self.device)
            pos = (pos - self.norm["position_mean"]) / self.norm["position_std"]
            with t.inference_mode():
                block = self.model(img[None], pos[None])[0]
                block = block * self.norm["action_std"] + self.norm["action_mean"]
                if not t.isfinite(block).all():
                    raise FloatingPointError("ACT returned a non-finite action")
                horizon = self.horizon if execution_horizon is None else execution_horizon
                self.queue.extend(block[:horizon].clamp(0, 512).cpu().numpy())
        return self.queue.popleft()


class GuardedACT:
    """Coverage-based release and bounded ACT chunk execution in simulation."""
    def __init__(self, policy, success_coverage, adaptive=True, auto_lift=True):
        self.policy = policy
        self.threshold = success_coverage
        self.adaptive = adaptive
        self.auto_lift = auto_lift
        self.fine_coverage = max(0.0, success_coverage - .15)
        self.phase = "pushing"
        self.hold_xy = None
        self.hold_streak = 0
        self.history = deque(maxlen=30)
        self.last_recovery_step = -30
        self.recovery_count = 0
        self.recovering = False
        self.was_fine = False

    def step(self, env, step):
        coverage = env.coverage()
        if self.auto_lift and coverage >= self.threshold:
            if self.hold_xy is None:
                self.hold_xy = env.tip_pos()[:2]
                self.policy.queue.clear()
                self.history.clear()
                self.recovering = False
            env.release_contact(self.hold_xy)
            self.hold_streak = self.hold_streak + 1 if env.coverage() >= self.threshold else 0
            self.phase = "success hold" if self.hold_streak >= 10 else "settling"
            return {"action_board": None, "target_xy": self.hold_xy.tolist(),
                    "control_phase": self.phase, "act_horizon": 0, "recovery_started": False}

        if self.hold_xy is not None:
            self.hold_xy = None
            self.hold_streak = 0
            self.policy.queue.clear()
        fine = self.adaptive and coverage >= self.fine_coverage
        if fine != self.was_fine and not self.recovering:
            self.policy.queue.clear()
        self.was_fine = fine
        if self.recovering and not self.policy.queue:
            self.recovering = False

        # Repeated early chunk actions can stay near the current tip. When the
        # block has barely moved for 3 seconds, allow a longer ACT continuation.
        recovery_started = False
        if (self.adaptive and len(self.history) == self.history.maxlen
                and step - self.last_recovery_step >= 30):
            values = np.asarray(self.history)
            block_motion = np.max(np.linalg.norm(values[:, 1:3] - values[-1, 1:3], axis=1))
            tip_motion = np.max(np.linalg.norm(values[:, 3:5] - values[-1, 3:5], axis=1))
            if np.ptp(values[:, 0]) < .01 and block_motion < .002 and tip_motion < .012:
                self.policy.queue.clear()
                self.recovering = True
                self.last_recovery_step = step
                self.recovery_count += 1
                recovery_started = True
        horizon = self.policy.horizon
        if fine:
            horizon = min(2, horizon)
        if self.recovering:
            horizon = min(12, self.policy.model.chunk_size)
        uv = self.policy.action(env, execution_horizon=horizon)
        target = env.execute_xy(board_to_xy(uv), max_displacement=.004 if fine else None)
        self.history.append([env.coverage(), *env.block_pose()[0][:2], *env.tip_pos()[:2]])
        self.phase = "pushing"
        if fine:
            self.phase = "fine pushing"
        if self.recovering:
            self.phase = "ACT continuation"
        return {"action_board": uv.tolist(), "target_xy": target.tolist(),
                "control_phase": self.phase, "act_horizon": horizon,
                "recovery_started": recovery_started}


def display_frame(env, title, step, coverage, held, success_coverage, goal_streak, phase,
                  view="standard"):
    if env.tool == "fingers":
        phase += f" | Alignment {env.finger_bar_alignment_error():.1f} deg"
    if view == "dual":
        width, height = FRAME_SIZES[view]
        canvas = np.full((height, width, 3), (245, 246, 244), dtype=np.uint8)
        canvas[32:512, :480] = cv2.cvtColor(
            env.camera("pusht_demo_top", 480, 480), cv2.COLOR_RGB2BGR)
        canvas[32:512, 484:] = cv2.cvtColor(
            env.camera("pusht_demo_side", 480, 480), cv2.COLOR_RGB2BGR)
        for text, position, scale in (
            ("Top camera", (12, 23), .55), ("Side camera", (496, 23), .55),
            (title, (12, 535), .47),
            (f"Coverage {coverage:.1%} | Goal {success_coverage:.0%} | Hold {min(goal_streak, 10)}/10"
             f" | Step {step} | {phase}", (12, 558), .46),
            ("N next / R replay / Space pause / Esc close", (12, 584), .43),
        ):
            cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale,
                        (51, 55, 58), 1, cv2.LINE_AA)
        return canvas
    camera = cv2.cvtColor(env.camera(), cv2.COLOR_RGB2BGR)
    canvas = np.full((548, 884, 3), (25, 29, 36), dtype=np.uint8)
    canvas[43:523, :640] = camera
    inset = cv2.resize(env.projected_rgb(), (233, 233), interpolation=cv2.INTER_NEAREST)
    canvas[97:330, 646:879] = cv2.cvtColor(inset, cv2.COLOR_RGB2BGR)
    for txt, xy, scale in (
        (title, (9, 29), .70), ("Model input: state projection", (645, 78), .47),
        (f"Step {step} | Coverage {coverage:.1%}", (646, 359), .52),
        (f"Goal {success_coverage:.0%} | Hold {min(goal_streak, 10)}/10", (646, 389), .49),
        (f"Hold 90%: {held[1] >= 10} | 95%: {held[2] >= 10}", (646, 417), .43),
        (phase, (646, 450), .51),
        ("N: next   R: replay   Space: pause   Esc: close", (12, 541), .49),
    ):
        cv2.putText(canvas, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (234, 239, 245), 1, cv2.LINE_AA)
    return canvas


def run(args):
    if args.mode == "scripted" and args.episodes != 1:
        raise ValueError("The scripted contact check uses one fixed scene")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source_digest = sha256(Path(__file__).read_bytes()).hexdigest()
    env = suite.make("PJ7PandaPushT", offscreen=args.show or args.video,
                     success_coverage=args.success_coverage, view=args.view, tool=args.tool)
    title = "PJ7 Push-T | MuJoCo + robosuite | Panda"
    if args.view == "dual":
        title += " | Top + Side"
    index = 0
    try:
        policy = None if args.mode == "scripted" else FrozenACT(args.device, args.execute_steps, args.policy_pointer)
        label = ("Scripted contact check (no learned policy)" if policy is None
                 else f"ACT seed {policy.seed} / step {policy.step:,} | Panda Push-T")
        if policy and not args.auto_lift:
            label += " | Auto lift OFF"
        if args.tool == "fingers":
            label += " | Fingers parallel to T bar"
        while args.show or index < args.episodes:
            seed = args.seed + index
            scene = scene_for(seed, scripted=policy is None)
            env.reset_scene(scene)
            trace = []
            streak = [0, 0, 0]
            best_hold = [0, 0, 0]
            goal_streak = 0
            goal_best_hold = 0
            goal_completion_step = None
            start_pos = env.block_pose()[0]
            initial_coverage = env.coverage()
            initial_state = {"tip_xyz": env.tip_pos().tolist(), "block_xyz": start_pos.tolist(),
                             "sampled_yaw": scene.yaw, "goal_xy": CENTER.tolist(), "goal_yaw": GOAL_YAW}
            if args.tool == "fingers":
                initial_state["finger_bar_alignment_error_deg"] = env.finger_bar_alignment_error()
            if policy:
                policy.queue.clear()
            guard = None
            if policy and args.control in ("stop", "guarded"):
                guard = GuardedACT(policy, args.success_coverage, adaptive=args.control == "guarded",
                                   auto_lift=args.auto_lift)
            writer = None
            if args.video:
                writer = cv2.VideoWriter(str(out / f"episode_{seed}.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"), POLICY_HZ, FRAME_SIZES[args.view])
                if not writer.isOpened():
                    raise RuntimeError("Could not open MP4 video writer")
            paused = False
            step = 0
            last_frame = None
            try:
                (out / "status.json").write_text(json.dumps(
                    {"status": "running", "seed": seed, "checkpoint": policy.path if policy else None,
                     "auto_lift": guard.auto_lift if guard else False,
                     "view": args.view, "tool": args.tool}),
                    encoding="utf-8")
                if args.show:
                    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
                    frame_width, frame_height = FRAME_SIZES[args.view]
                    cv2.resizeWindow(title, frame_width, frame_height)
                    last_frame = display_frame(env, label, 0, initial_coverage, streak,
                                               args.success_coverage, goal_streak, "Ready", args.view)
                while args.show or step < args.steps:
                    tick = time.monotonic()
                    if not paused and step < args.steps:
                        if guard:
                            control = guard.step(env, step)
                        elif policy:
                            uv = policy.action(env)
                            target = board_to_xy(uv)
                            env.execute_xy(target)
                            control = {"action_board": uv.tolist(), "target_xy": target.tolist(),
                                       "control_phase": "baseline ACT", "act_horizon": args.execute_steps,
                                       "recovery_started": False}
                        else:
                            # A straight, aligned push towards a fixed target; for contact verification only.
                            target = np.asarray(scene.pusher_xy) + PUSH_DIR * (.148 * min(1, (step + 1) / 43))
                            uv = xy_to_board(target)
                            env.execute_xy(target)
                            control = {"action_board": uv.tolist(), "target_xy": target.tolist(),
                                       "control_phase": "scripted contact check", "act_horizon": 0,
                                       "recovery_started": False}
                        step += 1
                        coverage = env.coverage()
                        for k, threshold in enumerate([.80, .90, .95]):
                            streak[k] = streak[k] + 1 if coverage >= threshold else 0
                            best_hold[k] = max(best_hold[k], streak[k])
                        goal_streak = goal_streak + 1 if coverage >= args.success_coverage else 0
                        goal_best_hold = max(goal_best_hold, goal_streak)
                        if goal_completion_step is None and goal_streak >= 10:
                            goal_completion_step = step
                        pos, rotation = env.block_pose()
                        trace.append(dict(step=step, **control,
                                          tip_xyz=env.tip_pos().tolist(), block_xyz=pos.tolist(),
                                          block_rotation=rotation.tolist(),
                                          block_yaw=float(np.arctan2(rotation[1, 0], rotation[0, 0])),
                                          coverage=coverage, contact_samples=env.contact_substep_samples))
                        if args.tool == "fingers":
                            trace[-1]["finger_bar_alignment_error_deg"] = env.finger_bar_alignment_error()
                        if args.show or writer:
                            phase = guard.phase if guard else control["control_phase"]
                            if step == args.steps and goal_streak < 10:
                                phase = "Time limit reached"
                            last_frame = display_frame(env, label, step, coverage, streak,
                                                       args.success_coverage, goal_streak, phase, args.view)
                            if writer:
                                writer.write(last_frame)
                        if step % 30 == 0 or step == args.steps:
                            print(f"seed={seed} step={step} coverage={coverage:.3f} contact={env.contact_substep_samples}", flush=True)
                    if not args.show:
                        continue
                    if last_frame is not None:
                        cv2.imshow(title, last_frame)
                    key = cv2.waitKey(max(1, int((1 / POLICY_HZ - (time.monotonic()-tick))*1000))) & 255
                    if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                        return
                    if key == 32:
                        paused = not paused
                    if key in (ord("r"), ord("n")):
                        if key == ord("r"):
                            index -= 1
                        break
            finally:
                if writer:
                    writer.release()
                if trace:
                    summary = {
                        "environment": "robosuite.PJ7PandaPushT", "robot": "Panda", "mode": args.mode,
                        "seed": seed, "steps": step, "complete": step == args.steps,
                        "robosuite": suite.__version__, "mujoco": mujoco.__version__, "initial_state": initial_state,
                        "source_sha256": source_digest,
                        "coverage_method": "OpenCV convex intersections in board pixel coordinates / 6300 px^2",
                        "policy_hz": POLICY_HZ, "arm_hz": ARM_HZ,
                        "observation": "MuJoCo-state projection to 96x96 RGB + live physical tip XY" if policy else None,
                        "checkpoint": policy.path if policy else None,
                        "checkpoint_sha256": policy.digest if policy else None,
                        "execute_steps": args.execute_steps if policy else None,
                        "control": args.control if policy else "scripted",
                        "view": args.view,
                        "tool": args.tool,
                        "gripper_orientation": ("Parallel to live T bar using MuJoCo pose"
                                                if args.tool == "fingers" else "Fixed downward"),
                        "success_coverage": args.success_coverage, "success_hold_steps": 10,
                        "goal_success": goal_best_hold >= 10, "goal_completion_step": goal_completion_step,
                        "final_goal_success": goal_streak >= 10,
                        "guard_settings": {"adaptive": guard.adaptive, "auto_lift": guard.auto_lift,
                            "fine_coverage": guard.fine_coverage,
                            "fine_max_displacement_m": .004, "fine_execution_horizon": min(2, policy.horizon),
                            "stall_window_steps": 30, "stall_coverage_range": .01,
                            "stall_block_motion_m": .002, "continuation_horizon": min(12, policy.model.chunk_size),
                            "stall_tip_motion_m": .012,
                            "release_height_m": TIP_Z + .06} if guard else None,
                        "act_continuations": guard.recovery_count if guard else 0,
                        "initial_coverage": initial_coverage, "max_coverage": max(x["coverage"] for x in trace),
                        "final_coverage": trace[-1]["coverage"], "hold80": best_hold[0] >= 10,
                        "hold90": best_hold[1] >= 10, "hold95": best_hold[2] >= 10,
                        "final_hold80": streak[0] >= 10, "final_hold90": streak[1] >= 10,
                        "final_hold95": streak[2] >= 10,
                        "contact_samples": env.contact_substep_samples,
                        "max_block_lift_m": float(max(x["block_xyz"][2] for x in trace) - start_pos[2]),
                        "block_displacement_m": float(np.linalg.norm(np.array(trace[-1]["block_xyz"][:2]) - start_pos[:2])),
                    }
                    (out / f"episode_{seed}.json").write_text(json.dumps({**summary, "trace": trace}, indent=2), encoding="utf-8")
                    print(json.dumps(summary), flush=True)
            index += 1
    finally:
        env.close()
        if args.show:
            cv2.destroyAllWindows()
        status = out / "status.json"
        if status.exists():
            status.write_text(json.dumps({"status": "closed", "mode": args.mode}), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["scripted", "act"], default="act")
    p.add_argument("--seed", type=int, default=73000)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--execute-steps", type=int, default=4)
    p.add_argument("--control", choices=["baseline", "stop", "guarded"], default="guarded")
    p.add_argument("--view", choices=["standard", "dual"], default="standard",
                   help="Display the standard layout or synchronized top and side MuJoCo cameras")
    p.add_argument("--tool", choices=["pusher", "fingers"], default="pusher",
                   help="Use the spherical pusher or Panda's physical two-finger gripper")
    p.add_argument("--no-auto-lift", dest="auto_lift", action="store_false",
                   help="Continue ACT planar actions after reaching the coverage threshold")
    p.add_argument("--success-coverage", type=float, default=.85)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--policy-pointer", type=Path)
    p.add_argument("--video", action="store_true")
    p.add_argument("--show", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.steps, args.episodes) < 1:
        p.error("steps and episodes must be positive")
    if not 0 < args.success_coverage <= 1:
        p.error("success-coverage must be in (0, 1]")
    if args.show and args.video:
        p.error("Record with --video separately to keep interactive restarts out of pilot evidence")
    run(args)


if __name__ == "__main__":
    main()
