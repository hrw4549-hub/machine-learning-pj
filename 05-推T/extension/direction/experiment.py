"""Branch replay and closed-loop evaluation for Panda Push-T direction correction."""
from __future__ import annotations

import argparse
import base64
from collections import deque
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import HORIZON, WEIGHT_PATH, WEIGHT_SHA, digest, load_act, metrics, write_json

import cv2
import mujoco
import numpy as np
import torch

SEEDS = {
    "probe": range(756000, 756056),
    "labels": range(756100, 756196),
    "development": range(757000, 757030),
    "confirmation": range(758000, 758100),
}
ANGLES = (0, 10, -10)
FOLLOW = 24
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


class Episode:
    def __init__(self, env, rp, policy, seed):
        self.env, self.rp, self.policy = env, rp, policy
        env.reset_scene(rp.scene_for(seed))
        policy.reset()
        self.policy.exec_steps = 4
        self.coverage = float(env.coverage())
        self.hold_target = None
        image = env.projected_rgb()
        tip = rp.xy_to_board(env.tip_pos()[:2]).astype(np.float32)
        self.images = deque((image, image), maxlen=2)
        self.positions = deque((tip, tip), maxlen=2)
        block, rot = env.block_pose()
        self.initial = {"tip_xyz": env.tip_pos().tolist(), "block_xyz": block.tolist(),
                        "block_rotation": rot.tolist()}

    def physics_state(self):
        sim = self.env.sim
        model, data = sim.model._model, sim.data._data
        state = np.empty(mujoco.mj_stateSize(model, STATE_SPEC))
        mujoco.mj_getState(model, data, state, STATE_SPEC)
        assert np.isfinite(state).all()
        return state

    def observe(self):
        self.coverage = float(self.env.coverage())
        tip = self.env.tip_pos()
        self.images.append(self.env.projected_rgb())
        self.positions.append(self.rp.xy_to_board(tip[:2]).astype(np.float32))
        return tip

    def prepare(self):
        if self.hold_target is None and self.coverage >= 0.955:
            self.hold_target = self.env.tip_pos()[:2].copy()
            self.policy.queue.clear()
        elif self.hold_target is not None and self.coverage < 0.95:
            self.hold_target = None

    def eligible(self):
        return self.hold_target is None and not self.policy.queue and .90 <= self.coverage < .955

    def observations(self):
        return np.stack(self.images), np.stack(self.positions)

    def prediction(self, need_features, *, steps=4):
        imgs, pos = self.observations()
        features = []
        if need_features:
            hook = self.policy.model.decoder_norm.register_forward_hook(
                lambda _module, _args, out: features.append(out[0, :4].mean(dim=0).cpu().numpy()))
        try:
            chunk = self.policy._predict_chunk(imgs, pos)[:steps]
        finally:
            if need_features:
                hook.remove()
        if not np.isfinite(chunk).all():
            raise RuntimeError("Non-finite ACT query")
        if not need_features:
            return chunk, None
        # Frozen decoder tokens, two tip positions and the four relative ACT targets.
        vector = np.concatenate((features[0], pos.reshape(-1) / 512,
                                 (chunk - pos[-1]).reshape(-1) / 512))
        return chunk, vector

    def rotate(self, chunk, angle):
        if angle == 0:
            return self.rp.board_to_xy(chunk)
        center = self.env.tip_pos()[:2].copy()
        rad = np.deg2rad(angle)
        rotation = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
        points = self.rp.board_to_xy(chunk)
        return center + (points - center) @ rotation.T

    def step(self, chunk=None, angle=0, replay_xy=None):
        pushing = self.hold_target is None
        replan = pushing and not self.policy.queue
        if replay_xy is not None:
            assert pushing and replan
            for xy in replay_xy:
                self.policy.queue.append(xy)
            replan = True
        elif replan:
            if chunk is None:
                chunk, _ = self.prediction(False)
            self.policy.queue.extend(self.rotate(chunk, angle))
        xy = self.policy.queue.popleft() if pushing else self.hold_target
        target = self.env.execute_xy(xy)
        tip = self.observe()
        block, rotation = self.env.block_pose()
        if not (0 <= self.coverage <= 1 and np.isfinite(tip).all() and np.isfinite(block).all()):
            raise RuntimeError("Non-finite simulator step")
        return {"coverage": self.coverage, "target_xy": target.tolist(),
                "tip_xyz": tip.tolist(), "block_xyz": block.tolist(),
                "yaw": float(np.arctan2(rotation[1, 0], rotation[0, 0])),
                "replan": replan, "hold": not pushing, "contact_samples": self.env.contact_substep_samples}


def state_token(state):
    return hashlib.blake2b(state.tobytes(), digest_size=16).hexdigest()


def take_snapshot(episode, step, chunk, features):
    state = episode.physics_state()
    images, positions = episode.observations()
    frames = []
    for image in images:
        ok, encoded = cv2.imencode(".png", image)
        assert ok
        frames.append(base64.b64encode(encoded.tobytes()).decode("ascii"))
    block, rotation = episode.env.block_pose()
    yaw_error = np.arctan2(rotation[1, 0], rotation[0, 0]) - episode.rp.GOAL_YAW
    return {"step": step, "initial_coverage": episode.coverage,
            "full_state_hash": state_token(state), "integration_state": state.tolist(),
            "frames_png_base64": frames, "positions": positions.tolist(),
            "controller_history": {"rebuild": "replay baseline targets up to step-1",
                                   "pending_targets": [], "hold_target": None},
            "position_error_mm": float(np.linalg.norm(block[:2] - episode.rp.CENTER) * 1000),
            "yaw_error_deg": float(abs((np.rad2deg(yaw_error) + 180) % 360 - 180)),
            "original_board_chunk": chunk.tolist(), "features": features.tolist()}


def replay_prefix(env, rp, policy, baseline, snapshot, seed):
    episode = Episode(env, rp, policy, seed)
    assert episode.initial == baseline["initial_state"]
    prefix = baseline["trace"][:snapshot["step"] - 1]
    past = None
    for i, old in enumerate(prefix):
        env.execute_xy(old["target_xy"])
        if i >= len(prefix) - 2:
            episode.observe()
        past = old
    assert episode.coverage == snapshot["initial_coverage"]
    assert state_token(episode.physics_state()) == snapshot["full_state_hash"]
    images, positions = episode.observations()
    assert positions.tolist() == snapshot["positions"]
    for image, encoded in zip(images, snapshot["frames_png_base64"]):
        stored = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert np.array_equal(image, stored)
    assert past is not None
    episode.hold_target = np.asarray(past["target_xy"]) if past["hold"] else None
    episode.prepare()
    assert episode.eligible()
    return episode


def branch(env, rp, policy, baseline, snapshot, seed, angle):
    episode = replay_prefix(env, rp, policy, baseline, snapshot, seed)
    chunk = np.asarray(snapshot["original_board_chunk"], dtype=np.float32)
    targets = episode.rotate(chunk, angle)
    trace = [episode.step(replay_xy=targets)]
    for _ in range(1, FOLLOW):
        episode.prepare()
        trace.append(episode.step())
    coverage = [r["coverage"] for r in trace]
    return {"angle": angle, "trace": trace, "end_min10": min(coverage[-10:]),
            "min_all24": min(coverage), "peak": max(coverage),
            "end": coverage[-1], "end_state_hash": state_token(episode.physics_state())}


def rollout(env, rp, policy, seed, *, collect=False, selector=None):
    episode = Episode(env, rp, policy, seed)
    snapshots = []
    trace = []
    corrected = 0
    for step in range(1, HORIZON + 1):
        episode.prepare()
        collect_now = (collect and len(snapshots) < 2 and step + FOLLOW - 1 <= HORIZON
                       and (not snapshots or step - snapshots[-1]["step"] >= FOLLOW))
        if (collect_now or selector) and episode.eligible():
            chunk, feature = episode.prediction(True)
            if collect_now:
                snapshots.append(take_snapshot(episode, step, chunk, feature))
            angle = selector(feature) if selector else 0
            corrected += angle != 0
            trace.append(episode.step(chunk=chunk, angle=angle))
        else:
            trace.append(episode.step())
    values = [t["coverage"] for t in trace]
    return {"seed": seed, "initial_state": episode.initial, "trace": trace,
            "hold90": metrics(values, .90), "hold95": metrics(values, .95),
            "queries": sum(t["replan"] for t in trace), "corrections": corrected,
            "final_coverage": values[-1], "peak_coverage": max(values)}, snapshots


def collect_scene(env, rp, policy, seed):
    baseline, snapshots = rollout(env, rp, policy, seed, collect=True)
    cases = []
    for snapshot in snapshots:
        original = branch(env, rp, policy, baseline, snapshot, seed, 0)
        duplicate = branch(env, rp, policy, baseline, snapshot, seed, 0)
        start = snapshot["step"] - 1
        assert original == duplicate, (seed, start + 1, "repeat mismatch")
        assert original["trace"] == baseline["trace"][start:start + FOLLOW], (
            seed, start + 1, "uninterrupted mismatch")
        cases.append({"snapshot": snapshot, "replay_verified": True,
                      "branches": [original, *(branch(env, rp, policy, baseline, snapshot, seed, a)
                                              for a in ANGLES[1:])]})
    return {"seed": seed, "baseline": baseline, "cases": cases}


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=SEEDS, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--head", type=Path, help="Frozen correction selector for evaluation")
    args = parser.parse_args()
    split = SEEDS[args.split]
    if not 0 <= args.shard < args.shards <= len(split):
        parser.error("Invalid shard")
    collect = args.split in ("probe", "labels")
    if collect == bool(args.head):
        parser.error("Supply --head only for closed-loop evaluation")
    seeds = list(split)[args.shard::args.shards]
    upstream = args.upstream.resolve()
    weight = upstream / WEIGHT_PATH
    if digest(weight) != WEIGHT_SHA:
        raise ValueError("Checkpoint fingerprint mismatch")
    sys.path.insert(0, str(upstream))
    from src.panda_env import CalibratedPandaPushT, rp

    random.seed(541)
    np.random.seed(541)
    torch.manual_seed(541)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    policy = load_act(weight, device)
    selector = None
    if args.head:
        from fit_selector import DirectionSelector
        selector = DirectionSelector(read(args.head))
        if args.split == "confirmation" and not selector.frozen:
            parser.error("Confirmation requires a selector frozen after development")

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "run.json"
    run = {"split": args.split, "seeds": seeds, "shard": args.shard, "shards": args.shards,
           "conditions": list(ANGLES) if collect else ["fixed4_settle", "direction"],
           "steps": HORIZON, "follow_steps": FOLLOW, "weight_sha256": WEIGHT_SHA,
           "source_sha256": {str(p.name): digest(p) for p in [
               Path(__file__), Path(rp.__file__), upstream / "src/panda_env.py",
               upstream / "src/models/act_plus.py", Path(__file__).resolve().parents[1] / "evaluate.py"]},
           "torch": version("torch"), "mujoco": version("mujoco"), "robosuite": version("robosuite"),
           "gpu": torch.cuda.get_device_name(), "selector_sha256": digest(args.head) if args.head else None}
    if manifest.exists() and read(manifest) != run:
        raise ValueError(f"Run configuration differs at {manifest}")
    if not manifest.exists():
        write_json(manifest, run)

    env = CalibratedPandaPushT(offscreen=False, success_coverage=.90,
                              view="dual", proj_mode="aligned", servo_mode="calibrated")
    try:
        for seed in seeds:
            path = args.output / f"{seed}.json.gz"
            if path.exists():
                continue
            if collect:
                row = collect_scene(env, rp, policy, seed)
                info = {"cases": len(row["cases"])}
            else:
                baseline, _ = rollout(env, rp, policy, seed)
                direction, _ = rollout(env, rp, policy, seed, selector=selector)
                assert baseline["initial_state"] == direction["initial_state"]
                row = {"seed": seed, "baseline": baseline, "direction": direction}
                info = {"terminal95": [baseline["hold95"]["final"], direction["hold95"]["final"]],
                        "corrections": direction["corrections"]}
            write_json(path, row)
            print(json.dumps({"seed": seed, **info}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
