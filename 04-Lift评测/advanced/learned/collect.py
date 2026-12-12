"""Record aligned-wrist Panda demonstrations with state and task-space command labels."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PARENT = Path(__file__).resolve().parents[1]
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

import numpy as np
from scipy.spatial.transform import Rotation

import evaluate_pick as pick
try:
    from evaluate_multi_pick import HOVER_STEPS, PLACEMENT, STEPS_PER_OBJECT, SixObjectPick
except ImportError:
    HOVER_STEPS = PLACEMENT = STEPS_PER_OBJECT = SixObjectPick = None

TRAIN = {"six": tuple(range(854000, 854036)), "dual": tuple(range(855000, 855036))}
DEV = {"six": tuple(range(854100, 854108)), "dual": tuple(range(855100, 855108))}
TEST = {"six": tuple(range(854200, 854224)), "dual": tuple(range(855200, 855230))}
REPLICATION = {"six": tuple(range(854300, 854324)), "dual": tuple(range(855300, 855330))}
PHASES = ("approach", "descend", "grasp", "lift", "transfer", "place", "release", "retreat")


def settings(task):
    if task == "six":
        if SixObjectPick is None:
            raise RuntimeError("Single-arm six-object module is excluded from this dual-arm submission package.")
        return 1, SixObjectPick, STEPS_PER_OBJECT, PLACEMENT, HOVER_STEPS
    return 2, pick.MultiObjectPick, pick.PICK_STEPS, .035, pick.APPROACH_STEPS


def observation(env, arm, cube, count, budget, initial, angle, drop):
    site = env.robots[arm].eef_site_id["right"]
    tip = env.sim.data.site_xpos[site]
    attitude = env.sim.data.site_xmat[site].reshape(3, 3)
    block = env.cube_positions()[cube]
    progress = count / budget
    width = env.object_specs()[cube][0][1]
    return np.asarray([*((initial - [.0, .0, .8]) * 5), *(drop * 5),
                       np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle),
                       *(tip - initial) * 5, *(block - initial) * 5, *attitude[:2, :2].ravel(),
                       width * 25, 1. if len(env.robots) == 2 else 0., float(arm),
                       progress, *np.sin(np.pi * progress * np.arange(1, 9)),
                       *np.cos(np.pi * progress * np.arange(1, 9))], dtype=np.float32)


class RecordingTrial(pick.Trial):
    def __init__(self, env, writer=None):
        super().__init__(env, writer)
        self.recordings = []
        self.phase_step = 0
        self.initial = None
        self.angle = None
        self.budget = STEPS_PER_OBJECT if isinstance(env, SixObjectPick) else pick.PICK_STEPS
        self.drops = (np.array([[.07, -.185], [.07, 0.], [.07, .185], [.21, -.185], [.21, 0.], [.21, .185]])
                      if isinstance(env, SixObjectPick)
                      else np.column_stack((np.full(3, pick.DROP_X), env.cube_positions()[:, 1])))

    def move(self, arm, cube, target, close, name, steps, rotation=pick.DOWN):
        if name == "approach":
            self.initial = self.env.cube_positions()[cube]
            self.phase_step = 0
            self.angle = self.env.cube_yaw(cube)
        step = self.env.step
        target = np.asarray(target)
        wrist = float(Rotation.from_matrix(rotation @ pick.DOWN.T).as_euler("xyz")[2])
        action = np.asarray([*((target - self.initial) * 5), np.cos(2 * wrist), np.sin(2 * wrist), float(close)],
                            dtype=np.float32)

        def record(control):
            obs = observation(self.env, arm, cube, self.phase_step, self.budget, self.initial, self.angle,
                              self.drops[cube])
            self.recordings.append((obs, action, PHASES.index(name), np.asarray(control, dtype=np.float32)))
            self.phase_step += 1
            return step(control)

        self.env.step = record
        try:
            super().move(arm, cube, target, close, name, steps, rotation)
        finally:
            self.env.step = step


def collect(args):
    arms, cls, budget, tolerance, approach = settings(args.task)
    seeds = (TRAIN if args.split == "train" else DEV)[args.task][args.shard::args.shards]
    base = pick.Trial
    trial = None

    def factory(env, writer):
        nonlocal trial
        trial = RecordingTrial(env, writer)
        return trial

    pick.Trial = factory
    env = pick.make_env(arms, False, elongated=True, env_class=cls)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        for seed in seeds:
            path = args.output / f"{seed}.npz"
            if path.exists():
                continue
            run = pick.run(env, seed, align_yaw=True, placement_tolerance=tolerance, approach_steps=approach)
            obs, commands, phase, osc = (np.asarray(part) for part in zip(*trial.recordings))
            assert obs.shape[0] == commands.shape[0] == budget * len(env.cubes)
            np.savez_compressed(path, obs=obs, commands=commands, phase=phase, osc=osc,
                                success=run["success"], successful_objects=sum(t["success"] for t in run["tasks"]),
                                seed=seed, budget=budget)
            print(args.task, args.split, seed, run["success"], flush=True)
    finally:
        env.close()
        pick.Trial = base


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("six", "dual"), required=True)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Invalid shard.")
    collect(args)
