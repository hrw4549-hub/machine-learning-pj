"""Paired Panda Push-T evaluation using the Task 5 ACT++ delivery unchanged."""
from __future__ import annotations

import argparse
from collections import deque
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
sys.dont_write_bytecode = True

import cv2
import numpy as np
import torch


HORIZON = 300
HOLD_STEPS = 10
WEIGHT_PATH = Path("checkpoints/act_plus_v2_hold960_50k_seed33/best.pt")
WEIGHT_SHA = "45b9d1d4e95681460aff3f4f5346c9c8034168f02b0f31dcbe7dd888cf5635fb"
SPLITS = {
    "smoke": (753002,),
    "reproduction": tuple(range(753000, 753020)),
    "dev": tuple(range(754000, 754030)),
    "test": tuple(range(755000, 755100)),
}
CONDITIONS = {
    "fixed4": (4, None, None),
    "fixed1": (1, None, None),
    "adaptive": (4, 0.80, None),
    "adaptive_cap": (4, 0.80, 0.004),
    "fixed4_cap": (4, None, 0.004),
    "fixed1_cap": (1, None, 0.004),
    "fixed4_settle": (4, None, None),
}


def digest(path):
    with path.open("rb") as stream:
        result = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def metrics(values, threshold):
    streak = longest = 0
    first = None
    for step, value in enumerate(values, 1):
        streak = streak + 1 if value >= threshold else 0
        longest = max(longest, streak)
        if streak == HOLD_STEPS and first is None:
            first = step
    return {"success": first is not None, "final": streak >= HOLD_STEPS,
            "first_hold_step": first, "longest_hold": longest}


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temporary, "wt", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def load_act(weight, device):
    from src.models.act_plus import ACTPlus, ACTPlusPolicy

    payload = torch.load(weight, map_location="cpu", weights_only=True)
    cfg = payload["config"]
    model = ACTPlus(
        obs_horizon=2, chunk_size=16, d_model=256, nhead=8,
        num_encoder_layers=int(cfg["num_encoder_layers"]),
        num_decoder_layers=int(cfg["num_decoder_layers"]),
        num_cvae_layers=int(cfg["num_cvae_layers"]),
        dim_feedforward=1024, latent_dim=32, dropout=float(cfg["dropout"]),
        pretrained=False, use_groupnorm=bool(cfg["use_groupnorm"]),
    ).to(device)
    model.load_state_dict(payload["model"], strict=True)
    return ACTPlusPolicy(model, payload["normalization"], device=device,
                         exec_steps=4, action_mode=cfg["action_mode"])


def rollout(env, rp, policy, seed, condition, steps, *, reset_block=None):
    far_horizon, near_threshold, fine_cap = CONDITIONS[condition]
    env.reset_scene(rp.scene_for(seed))
    policy.reset()
    rgb = env.projected_rgb()
    tip = env.tip_pos()
    position = rp.xy_to_board(tip[:2]).astype(np.float32)
    block, rotation = env.block_pose()
    initial = {"tip_xyz": tip.tolist(), "block_xyz": block.tolist(),
               "block_rotation": rotation.tolist()}
    images = deque((rgb, rgb), maxlen=2)
    positions = deque((position, position), maxlen=2)
    coverage = float(env.coverage())
    execution_horizon = far_horizon
    hold_target = None
    trace = []
    policy_queries = 0
    disturbance = None
    start = time.perf_counter()
    for step in range(1, steps + 1):
        near = near_threshold is not None and coverage >= near_threshold
        horizon = 1 if near else far_horizon
        if horizon != execution_horizon:
            policy.queue.clear()
            execution_horizon = horizon
        policy.exec_steps = horizon
        if condition == "fixed4_settle":
            if hold_target is None and coverage >= 0.955:
                hold_target = tip[:2].copy()
                policy.queue.clear()
            elif hold_target is not None and coverage < 0.95:
                hold_target = None
        if hold_target is None:
            replan = not policy.queue
            action = np.asarray(policy.act(np.stack(images), np.stack(positions)), dtype=np.float32)
            goal_xy = rp.board_to_xy(action)
        else:
            replan = False
            goal_xy = hold_target
            action = rp.xy_to_board(hold_target)
        policy_queries += replan
        cap = fine_cap if coverage >= 0.80 else None
        target_xy = env.execute_xy(goal_xy, max_displacement=cap)
        coverage = float(env.coverage())
        tip = env.tip_pos()
        block, rotation = env.block_pose()
        if not (0 <= coverage <= 1 and np.isfinite(tip).all() and np.isfinite(block).all()):
            raise RuntimeError(f"Invalid simulator state at {seed=} {step=}")
        images.append(env.projected_rgb())
        positions.append(rp.xy_to_board(tip[:2]).astype(np.float32))
        trace.append({"step": step, "coverage": coverage, "replan": replan,
                      "horizon": 0 if hold_target is not None else horizon, "cap_m": cap,
                      "action_board": action.tolist(), "target_xy": target_xy.tolist(),
                      "tip_xyz": tip.tolist(), "block_xyz": block.tolist(),
                      "block_yaw": float(np.arctan2(rotation[1, 0], rotation[0, 0])),
                      "contact_samples": int(env.contact_substep_samples)})
        if reset_block is not None and step == reset_block.after_step:
            disturbance = reset_block.apply(env, trace[-1])
            policy.reset()
            hold_target = None
            coverage = disturbance["coverage_after"]
            tip = env.tip_pos()
            image = env.projected_rgb()
            position = rp.xy_to_board(tip[:2]).astype(np.float32)
            images = deque((image, image), maxlen=2)
            positions = deque((position, position), maxlen=2)
    values = [step["coverage"] for step in trace]
    result = {"seed": seed, "condition": condition, "initial_state": initial,
            "steps": steps, "policy_queries": policy_queries, "peak_coverage": max(values),
            "final_coverage": values[-1], "hold90": metrics(values, 0.90),
            "hold95": metrics(values, 0.95), "elapsed_rollout_s": time.perf_counter() - start,
            "trace": trace}
    if reset_block is not None:
        result["disturbance"] = disturbance
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="Sibling of unpacked PJ7_Task5")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+", required=True)
    parser.add_argument("--smoke-steps", type=int, default=300)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--test-selection", type=Path, help="Development selection file required for test")
    args = parser.parse_args()
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("Conditions must be unique")
    if args.split != "smoke" and args.smoke_steps != HORIZON:
        parser.error("Only smoke runs may change the horizon")
    if not 1 <= args.smoke_steps <= HORIZON:
        parser.error("Invalid rollout horizon")
    if args.split == "test":
        if args.test_selection is None:
            parser.error("Test requires a frozen development selection")
        selected = json.loads(args.test_selection.read_text(encoding="utf-8"))
        if args.conditions != ["fixed4", selected["selected"]]:
            parser.error("Test conditions must match the frozen selection")

    if not 0 <= args.shard < args.shards <= len(SPLITS[args.split]):
        parser.error("Shard index must be in [0, shards) with at least one seed per shard")
    seeds = SPLITS[args.split][args.shard::args.shards]
    args.output.mkdir(parents=True, exist_ok=True)
    upstream = args.upstream.resolve()
    weight = upstream / WEIGHT_PATH
    if digest(weight) != WEIGHT_SHA:
        raise ValueError(f"Unexpected checkpoint contents: {weight}")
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
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA but no CUDA device is available")
    code = [Path(__file__).resolve(), Path(rp.__file__), upstream / "src/panda_env.py",
            upstream / "src/models/act_plus.py", *sorted(Path(rp.__file__).parent.glob("robosuite_assets/*.xml"))]
    identity = {"split": args.split, "seeds": list(seeds), "shard": args.shard, "shards": args.shards, "steps": args.smoke_steps,
                "hold_steps": HOLD_STEPS, "thresholds": [0.90, 0.95], "auto_lift": False,
                "projection": "aligned", "servo": "calibrated", "checkpoint_sha256": WEIGHT_SHA,
                "conditions": {c: list(CONDITIONS[c]) for c in args.conditions},
                "source_sha256": {p.name: digest(p) for p in code}, "python": platform.python_version(),
                "device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                "versions": {name: version(name) for name in (
                    "torch", "torchvision", "numpy", "mujoco", "robosuite", "scipy", "opencv-python")},
                "selection_sha256": digest(args.test_selection) if args.test_selection else None,
                "settle_coverage_thresholds": [0.955, 0.95] if "fixed4_settle" in args.conditions else None}
    manifest = args.output / "run.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != identity:
        raise ValueError(f"Run identity differs: {manifest}")
    if not manifest.exists():
        write_json(manifest, identity)

    policy = load_act(weight, device)
    env = CalibratedPandaPushT(offscreen=False, success_coverage=0.90,
                              view="dual", proj_mode="aligned", servo_mode="calibrated")
    try:
        for seed in seeds:
            for condition in args.conditions:
                destination = args.output / f"{seed}_{condition}.json.gz"
                if destination.exists():
                    continue
                row = rollout(env, rp, policy, seed, condition, args.smoke_steps)
                write_json(destination, row)
                print(json.dumps({k: value for k, value in row.items()
                                  if k not in {"initial_state", "trace"}}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
