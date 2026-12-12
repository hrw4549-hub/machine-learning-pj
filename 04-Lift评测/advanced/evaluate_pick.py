"""Scripted Panda feasibility tests for three-object and alternating-arm pick-and-place."""
from __future__ import annotations

import argparse
import gzip
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from scipy.spatial.transform import Rotation

SEEDS = tuple(range(771000, 771010))
N_CUBES = 3
HALF_SIZE = .022
TABLE_Z = .80
DROP_X = .17
LIFT = .08
HOLD = 10
APPROACH_STEPS = 30
PICK_STEPS = 199
DOWN = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
COLORS = ((.78, .15, .11, 1.), (.13, .42, .72, 1.), (.19, .59, .30, 1.))
ORIGINS = np.array([[-.025, -.18], [-.02, .17], [.02, -.07]])


class MultiObjectPick(ManipulationEnv):
    object_label = "Cube"

    def __init__(self, *, elongated=False, **kwargs):
        self.elongated = elongated
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()
        size = (.8, .8, .05)
        offsets = (0.,) if len(self.robots) == 1 else (-.25, .25)
        for robot, y in zip(self.robots, offsets):
            base = robot.robot_model.base_xpos_offset["table"](size[0])
            robot.robot_model.set_base_xpos(np.asarray(base) + [0., y, 0.])
        arena = TableArena(table_full_size=size, table_offset=(0., 0., TABLE_Z))
        arena.set_origin([0, 0, 0])
        self.cubes = [BoxObject(name=f"cube{index}", size=half_size, rgba=color, density=350)
                      for index, (half_size, color) in enumerate(self.object_specs())]
        self.model = ManipulationTask(mujoco_arena=arena,
                                      mujoco_robots=[r.robot_model for r in self.robots],
                                      mujoco_objects=self.cubes)

    def reward(self, action=None):
        return 0.

    def object_specs(self):
        half_size = (.056, .017, HALF_SIZE) if self.elongated else [HALF_SIZE] * 3
        return [(half_size, color) for color in COLORS]

    def place_scene(self, seed):
        self.reset()
        rng = np.random.default_rng(seed)
        origins = np.array([[-.04, -.19], [-.02, .17], [.02, -.045]]) if self.elongated else ORIGINS
        xy = origins + rng.uniform(-.01, .01, ORIGINS.shape)
        yaws = rng.uniform(-np.pi, np.pi, N_CUBES) if self.elongated else np.zeros(N_CUBES)
        for cube, point, yaw in zip(self.cubes, xy, yaws):
            joint = cube.joints[0]
            self.sim.data.set_joint_qpos(joint, [*point, TABLE_Z + HALF_SIZE + .001,
                                               np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)])
            self.sim.data.set_joint_qvel(joint, np.zeros(6))
        self.sim.forward()
        return np.column_stack((np.full(N_CUBES, DROP_X), xy[:, 1]))

    def cube_positions(self):
        return np.array([self.sim.data.get_body_xpos(cube.root_body) for cube in self.cubes])

    def cube_yaw(self, cube):
        matrix = self.sim.data.get_body_xmat(self.cubes[cube].root_body).reshape(3, 3)
        return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def make_env(arms, camera, *, elongated=False, env_class=MultiObjectPick):
    config = load_composite_controller_config(robot="Panda")
    config["body_parts"]["right"]["input_ref_frame"] = "world"
    return env_class(robots=["Panda"] * arms, controller_configs=config, elongated=elongated,
                           initialization_noise=None, control_freq=20, horizon=650,
                           has_renderer=False, has_offscreen_renderer=camera, use_camera_obs=False,
                           hard_reset=False, ignore_done=True, lite_physics=False)


class Trial:
    def __init__(self, env, writer=None):
        self.env, self.writer = env, writer
        self.sites = [robot.eef_site_id["right"] for robot in env.robots]
        self.home = np.array([env.sim.data.site_xpos[s] for s in self.sites])
        self.trace = []

    def move(self, arm, cube, target, close, name, steps, rotation=DOWN):
        env = self.env
        goals = self.home.copy()
        goals[arm] = target
        for _ in range(steps):
            moves = []
            for index, site in enumerate(self.sites):
                delta = goals[index] - env.sim.data.site_xpos[site]
                position = np.clip(.8 * delta / .05, -1., 1.)
                orientation = env.sim.data.site_xmat[site].reshape(3, 3)
                goal_rotation = rotation if index == arm else DOWN
                turn = Rotation.from_matrix(goal_rotation @ orientation.T).as_rotvec()
                gripper = 1. if index == arm and close else -1.
                moves.extend([*position, *np.clip(.8 * turn / .5, -1., 1.), gripper])
            assert len(moves) == env.action_dim
            env.step(np.asarray(moves))
            grasped = env._check_grasp(gripper=env.robots[arm].gripper["right"],
                                       object_geoms=env.cubes[cube].contact_geoms)
            positions = env.cube_positions()
            assert np.isfinite(positions).all()
            self.trace.append({"step": len(self.trace) + 1, "arm": arm, "cube": cube, "phase": name,
                               "cube_xyz": positions.tolist(), "grasped": bool(grasped),
                               "eef_xyz": [env.sim.data.site_xpos[s].tolist() for s in self.sites]})
            if self.writer is not None and len(self.trace) % 2 == 0:
                frame = self.env.sim.render(width=640, height=480, camera_name="agentview")[::-1].copy()
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.rectangle(frame, (0, 0), (640, 39), (31, 34, 41), -1)
                cv2.putText(frame, f"Panda {arm + 1} | {env.object_label} {cube + 1} | {name}", (14, 27),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (246, 248, 250), 1, cv2.LINE_AA)
                self.writer.write(frame)


def run(env, seed, writer=None, *, align_yaw=False, placement_tolerance=.035, approach_steps=APPROACH_STEPS):
    destinations = env.place_scene(seed)
    initial = env.cube_positions()
    n_objects = len(env.cubes)
    initial_yaws = [env.cube_yaw(cube) for cube in range(n_objects)] if env.elongated else None
    arms = [index % len(env.robots) for index in range(n_objects)]
    trial = Trial(env, writer)
    tasks = []
    for cube, arm in enumerate(arms):
        x, y, z = env.cube_positions()[cube]
        drop = destinations[cube]
        yaw = env.cube_yaw(cube) if env.elongated else 0.
        wrist_yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2 if align_yaw else 0.
        rotation = Rotation.from_euler("z", wrist_yaw).as_matrix() @ DOWN if align_yaw else DOWN
        trial.move(arm, cube, (x, y, z + .12), False, "approach", approach_steps, rotation)
        trial.move(arm, cube, (x, y, z + .005), False, "descend", 30, rotation)
        trial.move(arm, cube, (x, y, z + .005), True, "grasp", 18, rotation)
        start_lift = len(trial.trace)
        trial.move(arm, cube, (x, y, z + .13), True, "lift", 28, rotation)
        trial.move(arm, cube, (*drop, z + .13), True, "transfer", 38, rotation)
        lift_window = trial.trace[start_lift:]
        valid = [r["grasped"] and r["cube_xyz"][cube][2] >= initial[cube, 2] + LIFT
                 for r in lift_window]
        first_hold = next((lift_window[i]["step"] for i in range(HOLD - 1, len(valid))
                           if all(valid[i - HOLD + 1:i + 1])), None)
        trial.move(arm, cube, (*drop, z + .028), True, "place", 23, rotation)
        trial.move(arm, cube, (*drop, z + .028), False, "release", 12, rotation)
        trial.move(arm, cube, (*drop, z + .14), False, "retreat", 20, rotation)
        task = {"cube": cube, "arm": arm, "first_hold_step": first_hold}
        if env.elongated:
            task.update({"observed_yaw_rad": yaw, "wrist_yaw_rad": wrist_yaw})
        tasks.append(task)
    tail = np.array([r["cube_xyz"] for r in trial.trace[-HOLD:]])
    for cube, task in enumerate(tasks):
        error = np.linalg.norm(tail[:, cube, :2] - destinations[cube], axis=1)
        z = tail[:, cube, 2]
        task["placed"] = bool(np.all(error <= placement_tolerance) and np.all(np.abs(z - (TABLE_Z + HALF_SIZE)) <= .015))
        task["success"] = task["first_hold_step"] is not None and task["placed"]
        task["final_error_mm"] = float(error[-1] * 1000)
    row = {"seed": seed, "arms": len(env.robots), "initial_cube_xyz": initial.tolist(),
           "targets_xy": destinations.tolist(), "tasks": tasks, "success": all(t["success"] for t in tasks),
           "steps": len(trial.trace), "trace": trial.trace}
    if initial_yaws is not None:
        row["initial_cube_yaw_rad"] = initial_yaws
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", type=int, choices=(1, 2), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    env = make_env(args.arms, args.video)
    results = []
    try:
        for index, seed in enumerate(args.seeds):
            writer = None
            if index == 0 and args.video:
                path = args.output / f"panda{args.arms}_{seed}.mp4"
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot open video writer for {path}")
            try:
                row = run(env, seed, writer)
            finally:
                if writer is not None:
                    writer.release()
            with gzip.open(args.output / f"panda{args.arms}_{seed}.json.gz", "wt", encoding="utf-8") as stream:
                json.dump(row, stream, allow_nan=False)
            summary = {k: v for k, v in row.items() if k != "trace"}
            results.append(summary)
            print(json.dumps(summary), flush=True)
    finally:
        env.close()
    stats = {"arms": args.arms, "episodes": len(results), "successful_episodes": sum(r["success"] for r in results),
             "successful_lifts": sum(t["first_hold_step"] is not None for r in results for t in r["tasks"]),
             "successful_placements": sum(t["success"] for r in results for t in r["tasks"]),
             "versions": {n: version(n) for n in ("mujoco", "robosuite", "numpy", "opencv-python")},
             "results": results}
    (args.output / f"panda{args.arms}_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
