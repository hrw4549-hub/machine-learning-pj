"""Reset the T pose halfway through paired closed-loop Panda rollouts."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "recontact"))
from evaluate_recontact import STALL, contact, continuation, digest, load_act, protected, rollout, write_json
from evaluate import HORIZON, WEIGHT_PATH, WEIGHT_SHA

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

SEEDS = tuple(range(770000, 770030))
AFTER_STEP = 150
OFFSETS = ((0., 0.), (.05, 0.), (-.05, 0.), (0., .05), (0., -.05))
METHODS = ("received_clean", "current_clean", "received_reset", "current_reset")


@dataclass(frozen=True)
class ResetBlock:
    xyz: tuple
    rotation: tuple
    offset_xy: tuple
    after_step: int = AFTER_STEP

    def apply(self, env, before):
        # Preserve the robot and clock. Remove momentum only from the free T joint.
        env.sim.forward()
        tip = env.tip_pos().copy()
        quat = Rotation.from_matrix(self.rotation).as_quat()
        joint = env.tee.joints[0]
        env.sim.data.set_joint_qpos(joint, [*self.xyz, quat[3], *quat[:3]])
        env.sim.data.set_joint_qvel(joint, np.zeros(6))
        start, stop = env.sim.model.get_joint_qvel_addr(joint)
        env.sim.data.qacc_warmstart[start:stop] = 0.
        env.sim.forward()
        xyz, rot = env.block_pose()
        assert np.allclose(xyz, self.xyz, atol=1e-12) and np.allclose(rot, self.rotation, atol=1e-12)
        assert np.allclose(env.tip_pos(), tip, rtol=0., atol=1e-12)
        for k in range(env.sim.data.ncon):
            collision = env.sim.data.contact[k]
            geom1, geom2 = collision.geom1, collision.geom2
            assert not (geom1 in env.tip_collision_ids and geom2 in env.tee_geom_ids
                        or geom2 in env.tip_collision_ids and geom1 in env.tee_geom_ids)
        return {"after_step": self.after_step, "block_before": before["block_xyz"], "block_after": xyz.tolist(),
                "rotation_after": rot.tolist(), "offset_xy": list(self.offset_xy), "tip_xyz": tip.tolist(),
                "coverage_before": before["coverage"], "coverage_after": float(env.coverage())}


def placement(rp, clean):
    original, comparison = clean
    initial = original["initial_state"]
    assert initial == comparison["initial_state"]
    xyz = np.array(initial["block_xyz"])
    rotation = np.asarray(initial["block_rotation"])
    tips = [tuple(row["trace"][AFTER_STEP - 1]["tip_xyz"][:2]) for row in clean]
    for offset in OFFSETS:
        target = xyz + [*offset, 0.]
        pieces = [np.float32(p) for p in rp.tee_pieces(target[:2], rotation)]
        if any(np.abs(piece - rp.CENTER).max() > .205 for piece in pieces):
            continue
        if all(cv2.pointPolygonTest(piece, tip, True) < -.019 for piece in pieces for tip in tips):
            return ResetBlock(tuple(target), tuple(map(tuple, rotation)), offset)
    raise ValueError(f"No common collision-free reset pose at seed {original['seed']}")


def run(env, rp, policy, seed, method, event):
    if method.startswith("received"):
        row = rollout(env, rp, policy, seed, "fixed4", HORIZON, reset_block=event)
    else:
        row = contact.run_episode(env, rp, policy, seed, "geometry",
                                  recovery_allowed=lambda trace: not protected(trace),
                                  continuation=continuation, reset_block=event)
    row["condition"] = method
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= len(SEEDS):
        parser.error("Invalid shard")
    upstream = args.upstream.resolve()
    sys.path.insert(0, str(upstream))
    from src.panda_env import CalibratedPandaPushT, rp

    weights = upstream / WEIGHT_PATH
    if digest(weights) != WEIGHT_SHA:
        raise ValueError("ACT++ checkpoint fingerprint mismatch")
    random.seed(541)
    np.random.seed(541)
    torch.manual_seed(541)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    seeds = list(SEEDS[args.shard::args.shards])
    files = [Path(__file__), Path(rollout.__code__.co_filename), Path(continuation.__code__.co_filename),
             Path(protected.__code__.co_filename), Path(contact.__file__),
             Path(contact.Episode.step.__code__.co_filename), Path(contact.ContactPush.target.__code__.co_filename),
             Path(contact.candidates.__code__.co_filename), Path(rp.__file__), upstream / "src/panda_env.py",
             upstream / "src/models/act_plus.py", *Path(rp.__file__).parent.glob("robosuite_assets/*.xml")]
    settings = {"after_step": AFTER_STEP, "horizon": HORIZON, "offsets": [list(x) for x in OFFSETS],
                "weights_sha256": WEIGHT_SHA, "methods": list(METHODS), "stall": STALL,
                "source_sha256": {p.name: digest(p) for p in files}, "gpu": torch.cuda.get_device_name(),
                "versions": {n: version(n) for n in ("numpy", "scipy", "mujoco", "robosuite", "torch", "opencv-python")}}
    out = args.root.resolve() / f"shard{args.shard}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    identity = {"settings": settings, "seeds": seeds, "shards": args.shards, "shard": args.shard}
    if manifest.exists() and contact.read(manifest) != identity:
        raise ValueError(f"Incompatible shard manifest {manifest}")
    if not manifest.exists():
        write_json(manifest, identity)
    policy = load_act(weights, torch.device("cuda"))
    env = CalibratedPandaPushT(offscreen=False, success_coverage=.90, view="dual",
                              proj_mode="aligned", servo_mode="calibrated")
    try:
        for seed in seeds:
            clean = []
            reset = None
            for method in METHODS:
                path = out / f"{seed}_{method}.json.gz"
                if method == "received_reset":
                    reset = placement(rp, clean)
                if path.exists():
                    row = contact.read(path)
                else:
                    row = run(env, rp, policy, seed, method, reset)
                    write_json(path, row)
                if reset is None:
                    clean.append(row)
                print(json.dumps({"seed": seed, "condition": method,
                                  "final90": row["hold90"]["final"], "final95": row["hold95"]["final"],
                                  "disturbance": row.get("disturbance")}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
