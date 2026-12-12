"""Evaluate ACT-generated position, wrist rotation and gripper commands in simulation."""
from __future__ import annotations

import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from act import ACT
from collect import observation, settings
from collect import DEV, TEST, REPLICATION
try:
    from phase_policy import PhasePolicy
except ImportError:
    PhasePolicy = None
try:
    from precise_policy import PreciseGraspPolicy
except ImportError:
    PreciseGraspPolicy = None
import evaluate_pick as pick


def control(env, sites, home, active, motion, initial, wrist_control):
    target = initial + motion[:3] / 5
    angle = .5 * np.arctan2(motion[4], motion[3])
    wrist = Rotation.from_euler("z", angle).as_matrix() @ pick.DOWN
    actions = []
    for index, site in enumerate(sites):
        xy = target if index == active else home[index]
        matrix = wrist if index == active else pick.DOWN
        current = env.sim.data.site_xmat[site].reshape(3, 3)
        if index == active and wrist_control == "nearest" and np.sum(matrix[:, :2] * current[:, :2]) < 0:
            # The two fingers are interchangeable under a half turn about the wrist axis.
            matrix = matrix * [-1., -1., 1.]
        error = Rotation.from_matrix(matrix @ current.T).as_rotvec()
        grip = 1. if motion[5] >= 0 and index == active else -1.
        actions.extend([*np.clip(16. * (xy - env.sim.data.site_xpos[site]), -1., 1.),
                        *np.clip(1.6 * error, -1., 1.), grip])
    env.step(np.asarray(actions))


@torch.inference_mode()
def episode(env, model, task, seed, execute, wrist_control="canonical"):
    _, _, budget, tolerance, _ = settings(task)
    targets = env.place_scene(seed)
    initial = env.cube_positions()
    sites = [robot.eef_site_id["right"] for robot in env.robots]
    home = np.array([env.sim.data.site_xpos[site] for site in sites])
    tail = deque(maxlen=pick.HOLD)
    records = []
    for cube, drop in enumerate(targets):
        arm = cube % len(sites)
        origin = env.cube_positions()[cube]
        angle = env.cube_yaw(cube)
        past = None
        pending = deque()
        first, streak = None, 0
        for count in range(budget):
            current = observation(env, arm, cube, count, budget, origin, angle, drop)
            if not pending:
                pair = np.stack((past if past is not None else current, current))
                chunk = model(torch.from_numpy(pair[None]))[0][0].numpy()
                pending.extend(chunk[:execute])
            past = current
            control(env, sites, home, arm, pending.popleft(), origin, wrist_control)
            positions = env.cube_positions()
            grasped = env._check_grasp(gripper=env.robots[arm].gripper["right"],
                                       object_geoms=env.cubes[cube].contact_geoms)
            streak = streak + 1 if grasped and positions[cube, 2] >= initial[cube, 2] + pick.LIFT else 0
            if streak == pick.HOLD and first is None:
                first = cube * budget + count + 1
            tail.append(positions)
        records.append({"object": cube, "arm": arm, "first_hold_step": first})
    final = np.asarray(tail)
    for cube, record in enumerate(records):
        error = np.linalg.norm(final[:, cube, :2] - targets[cube], axis=1)
        on_table = np.abs(final[:, cube, 2] - (pick.TABLE_Z + pick.HALF_SIZE)) <= .015
        record.update(placed=bool(np.all((error <= tolerance) & on_table)),
                      error_mm=float(1000 * error[-1]))
        record["success"] = record["first_hold_step"] is not None and record["placed"]
    return {"seed": seed, "success": all(r["success"] for r in records), "objects": records}


PRECISION_TEST = tuple(range(857200, 857248))
SPLITS = {"dev": DEV, "test": TEST, "replication": REPLICATION, "precision_test": {"six": PRECISION_TEST}}
MODELS = {"act": ACT}
if PhasePolicy is not None:
    MODELS["phase"] = PhasePolicy
if PreciseGraspPolicy is not None:
    MODELS["precise"] = PreciseGraspPolicy


def run(args):
    torch.set_num_threads(1)
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model_class = MODELS[payload["config"].get("architecture", "act")]
        if PreciseGraspPolicy is not None and model_class is PreciseGraspPolicy and args.task != "six":
            raise ValueError("The precise policy is trained on the single-arm task.")
        model = model_class(**payload["config"]["model"])
        model.load_state_dict(payload["model"])
        model.eval()
    arms, klass, _, tolerance, approach = settings(args.task)
    env = pick.make_env(arms, False, elongated=True, env_class=klass)
    seeds = SPLITS[args.split][args.task]
    seeds = seeds[args.shard::args.shards]
    if args.limit:
        seeds = seeds[:args.limit]
    records = []
    started = perf_counter()
    try:
        for seed in seeds:
            if args.checkpoint:
                result = episode(env, model, args.task, seed, args.execute, args.wrist_control)
            else:
                scripted = pick.run(env, seed, align_yaw=True, placement_tolerance=tolerance, approach_steps=approach)
                result = {"seed": seed, "success": scripted["success"], "objects": scripted["tasks"]}
            records.append(result)
            print(seed, result["success"], [int(x["success"]) for x in result["objects"]], flush=True)
    finally:
        env.close()
    summary = {"task": args.task, "split": args.split, "execute": args.execute,
               "wrist_control": args.wrist_control, "episodes": len(records),
               "success": sum(r["success"] for r in records), "seconds": perf_counter() - started,
               "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
               "objects": sum(len(r["objects"]) for r in records),
               "objects_lifted": sum(obj["first_hold_step"] is not None for r in records for obj in r["objects"]),
               "objects_success": sum(obj["success"] for r in records for obj in r["objects"])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({**summary, "results": records}, indent=2), encoding="utf8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("six", "dual"), required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", type=int, default=3, choices=(1, 2, 3, 4))
    parser.add_argument("--wrist-control", choices=("canonical", "nearest"), default="canonical")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Invalid shard.")
    if args.wrist_control != "canonical" and not args.checkpoint:
        parser.error("Wrist control variants require a learned checkpoint.")
    if args.task not in SPLITS[args.split]:
        parser.error("The selected split does not include this task.")
    run(args)
