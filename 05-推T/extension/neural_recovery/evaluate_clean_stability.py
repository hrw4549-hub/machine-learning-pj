"""Compare frozen Push-T controllers over four disjoint undisturbed cohorts."""

import argparse
from collections import deque
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from evaluate import STEPS
from prepare_data import state, yaw
from unified_gru import UnifiedPolicy

ROUNDS = {f"round{i + 1}": list(range(1744430000 + 1000 * i, 1744430075 + 1000 * i)) for i in range(4)}
HASHES = {"gru": "3b2136dece7371bbdd3f5f40e0da2e8f768cf342689378f69964396679f10567",
          "route_a_82k": "6e82f8c96862f6596002e20b66612a4767acffe3a1f2aaaf4835a18193ca0b55"}
METHODS = tuple(HASHES)
HOLD_STEPS = 10


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def protocol(args):
    sys.path.insert(0, str(args.simulator / "code"))
    from protocol import write_json

    source = args.simulator / "simulator/PJ7_Task5/code/source"
    files = {
        "evaluator": Path(__file__), "unified_gru": Path(sys.modules[UnifiedPolicy.__module__].__file__),
        "panda_env": args.peer / "src/panda_env.py", "eval_panda": args.peer / "scripts/eval_panda.py",
        "act_plus": args.peer / "src/models/act_plus.py", "peer_data": args.peer / "src/data.py",
        "physics": source / "robosuite_pusht.py", "metrics": args.simulator / "code/protocol.py",
    }
    for path in sorted(source.glob("robosuite_assets/*.xml")):
        files[path.name] = path
    weights = {"gru": digest(args.gru), "route_a_82k": digest(args.route_a)}
    if weights != HASHES:
        raise ValueError("The supplied weights differ from the fixed short_only and Route A release.")
    settings = {"steps": STEPS, "hold_steps": HOLD_STEPS, "thresholds": [.90, .95], "disturbance": False,
                "rounds": ROUNDS, "checkpoints_sha256": weights,
                "sources_sha256": {k: digest(v) for k, v in files.items()},
                "versions": {n: version(n) for n in ("numpy", "torch", "mujoco", "robosuite", "opencv-python")},
                "route_a_temporal_ensemble": False, "route_a_execute": 4, "gru_execute": 2,
                "route_a_device": "cuda", "gru_device": "cpu", "projection": "aligned", "servo": "calibrated"}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError("The locked experiment settings changed.")
    else:
        write_json(manifest, settings)
    return digest(manifest)


def make_env(args):
    sys.path.insert(0, str(args.simulator / "simulator/PJ7_Task5/code/source"))
    sys.path.insert(0, str(args.peer))
    from src.panda_env import CalibratedPandaPushT, rp
    from protocol import compact_xml

    class CompactPanda(CalibratedPandaPushT):
        def _initialize_sim(self, xml_string=None):
            self._xml_processors.append(compact_xml)
            try:
                super()._initialize_sim(xml_string)
            finally:
                self._xml_processors.pop()

    rp.cv2.setNumThreads(1)
    env = CompactPanda(offscreen=False, success_coverage=.90, view="dual", proj_mode="aligned",
                       servo_mode="calibrated")
    return env, rp


class VisualActions:
    def __init__(self, args):
        from src.models.act_plus import ACTPlus, ACTPlusPolicy

        device = torch.device("cuda")
        ckpt = torch.load(args.route_a, map_location="cpu", weights_only=True)
        config = ckpt["config"]
        model = ACTPlus(
            obs_horizon=2, chunk_size=16, d_model=256, nhead=8,
            num_encoder_layers=int(config.get("num_encoder_layers", 4)),
            num_decoder_layers=int(config.get("num_decoder_layers", 4)),
            num_cvae_layers=int(config.get("num_cvae_layers", 4)),
            dim_feedforward=1024, latent_dim=32, dropout=float(config.get("dropout", .1)),
            pretrained=False, use_groupnorm=bool(config["use_groupnorm"]), dual_view=True,
        ).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        self.policy = ACTPlusPolicy(model, ckpt["normalization"], device=device, temporal_ensemble=False,
                                    ensemble_k=.05, exec_steps=4, action_mode=config["action_mode"])

    def reset(self, env, rp, seed):
        self.policy.reset()
        image = env.projected_dual_rgb()
        position = rp.xy_to_board(env.tip_pos()[:2]).astype(np.float32)
        self.images = deque((image, image), maxlen=2)
        self.positions = deque((position, position), maxlen=2)

    def action(self, env, rp, tick, tip, block, rotation):
        if tick > 1:
            self.images.append(env.projected_dual_rgb())
            self.positions.append(rp.xy_to_board(tip[:2]).astype(np.float32))
        return rp.board_to_xy(self.policy.act(np.stack(self.images), np.stack(self.positions)))


class StateActions:
    def __init__(self, args):
        self.policy = UnifiedPolicy(args.gru)

    def reset(self, env, rp, seed):
        self.policy.reset(seed)

    def action(self, env, rp, tick, tip, block, rotation):
        return self.policy.action(env, state(tip, block, yaw(rotation)))


@torch.inference_mode()
def episode(env, rp, policy, seed, method, manifest_hash):
    scene = rp.scene_for(seed)
    env.reset_scene(scene)
    tip = env.tip_pos()
    block, rotation = env.block_pose()
    initial = {"tip_xyz": tip.tolist(), "block_xyz": block.tolist(),
               "block_rotation": rotation.tolist(), "sampled_yaw": float(scene.yaw)}
    policy.reset(env, rp, seed)
    started = perf_counter()
    trace = []
    for step in range(1, STEPS + 1):
        target = env.execute_xy(policy.action(env, rp, step, tip, block, rotation))
        tip = env.tip_pos()
        block, rotation = env.block_pose()
        coverage = float(env.coverage())
        if not (np.isfinite([*tip, *block, *target, coverage]).all() and 0. <= coverage <= 1.):
            raise ValueError(f"Invalid simulation at seed {seed}, step {step}.")
        trace.append({"step": step, "target_xy": target.tolist(), "tip_xyz": tip.tolist(),
                      "block_xyz": block.tolist(), "coverage": coverage})
    return {"seed": seed, "method": method, "protocol_sha256": manifest_hash,
            "initial_state": initial, "trace": trace, "seconds": perf_counter() - started}


def run(args, manifest_hash):
    from protocol import read, write_json

    torch.set_num_threads(1)
    env, rp = make_env(args)
    policy = VisualActions(args) if args.method == "route_a_82k" else StateActions(args)
    try:
        if args.smoke:
            sequences = {"smoke": [767000]}
        else:
            sequences = ROUNDS
        for name, seeds in sequences.items():
            folder = args.output / name / args.method
            folder.mkdir(parents=True, exist_ok=True)
            for seed in seeds[args.shard::args.shards]:
                path = folder / f"{seed}.json.gz"
                if path.exists():
                    row = read(path)
                    if (row["seed"], row["method"], row["protocol_sha256"]) != (seed, args.method, manifest_hash):
                        raise ValueError(f"Wrong cached episode: {path}")
                else:
                    row = episode(env, rp, policy, seed, args.method, manifest_hash)
                    write_json(path, row)
                print(name, args.method, seed, round(row["trace"][-1]["coverage"], 6), round(row["seconds"], 2), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, default=Path(__file__).resolve().parent / "simulator")
    parser.add_argument("--peer", type=Path, required=True)
    parser.add_argument("--route-a", type=Path, required=True)
    parser.add_argument("--gru", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= min(map(len, ROUNDS.values())):
        parser.error("Invalid shard.")
    manifest_hash = protocol(args)
    if args.method:
        run(args, manifest_hash)


if __name__ == "__main__":
    main()

