"""Evaluate one Panda contact correction against paired ACT control."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys
from time import perf_counter

from probe_contacts import BRANCH_STEPS, ContactPush, WEIGHT_PATH, WEIGHT_SHA, candidates, digest, is_plateau, load_act, read, write_json
from experiment import Episode, HORIZON, metrics

import cv2
import numpy as np
import torch

SEEDS = {"development": range(761000, 761030), "confirmation": range(760000, 760100)}
METHODS = ("baseline", "geometry")


def run_episode(env, rp, policy, seed, method, *, planner=candidates, recovery_allowed=None,
                continuation=None, recontact=None, reset_block=None):
    episode = Episode(env, rp, policy, seed)
    controller, chosen = None, None
    remaining = 0
    blocked = []
    trace = []
    continued = None
    reconnected = None
    reconnect_controller = None
    disturbance = None
    segment_start = 0
    earlier_recoveries = []
    earlier_continuations = []
    start = perf_counter()
    for step in range(1, HORIZON + 1):
        chunk, reconnect_target = None, None
        local_step = step - segment_start
        history = trace[segment_start:] if segment_start else trace
        if remaining == 0:
            episode.prepare()
            if (method == "geometry" and chosen is None and reconnect_controller is None and local_step >= 13
                    and step + BRANCH_STEPS - 1 <= HORIZON and episode.eligible() and is_plateau(history, local_step)):
                position, rot = env.block_pose()
                yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
                plans = planner(rp, position[:2], yaw, env.tip_pos()[:2], episode.coverage)
                plan = next((p for p in plans if p["push_m"] == .003), None)
                if plan is not None and recovery_allowed is not None and not recovery_allowed(history):
                    blocked.append({"step": step, "coverage": episode.coverage})
                    plan = None
                if plan is not None:
                    chosen = {"step": step, "coverage": episode.coverage, "plan": plan}
                    remaining = BRANCH_STEPS
                    controller = ContactPush(plan)
            if remaining == 0:
                if episode.hold_target is None and not episode.policy.queue and reconnect_controller is None:
                    length = continuation(history, local_step) if continuation is not None and continued is None else 0
                    if length and step + length - 1 <= HORIZON:
                        chunk, _ = episode.prediction(False, steps=length)
                        continued = {"step": step, "coverage": episode.coverage, "chunk_steps": len(chunk)}
                    elif recontact is not None and reconnected is None:
                        plan = recontact(episode, trace, step)
                        if plan is not None:
                            reconnect_controller = ContactPush(plan)
                            reconnected = {"step": step, "coverage": episode.coverage, "plan": plan,
                                           "last_step": step - 1, "contact_samples_before": env.contact_substep_samples}
                if reconnect_controller is not None:
                    target, stage = reconnect_controller.target(env.tip_pos()[:2], episode.coverage)
                    if stage == "settle":
                        reconnected["reason"] = reconnect_controller.failure or "push_complete"
                        reconnected["contact_samples_added"] = (
                            env.contact_substep_samples - reconnected["contact_samples_before"])
                        reconnect_controller = None
                    else:
                        reconnect_target = target
                        reconnected["last_step"] = step
        if remaining > 0 or reconnect_target is not None:
            if remaining > 0:
                target, stage = controller.target(env.tip_pos()[:2], episode.coverage)
                remaining -= 1
            else:
                target, stage = reconnect_target, f"recontact_{stage}"
            applied = env.execute_xy(target)
            tip = episode.observe()
            block, rot = env.block_pose()
            if not (0 <= episode.coverage <= 1 and np.isfinite(tip).all() and np.isfinite(block).all()):
                raise ValueError(f"Invalid simulator state at {seed=} {step=}")
            row = {"coverage": episode.coverage, "target_xy": applied.tolist(), "tip_xyz": tip.tolist(),
                   "block_xyz": block.tolist(), "yaw": float(np.arctan2(rot[1, 0], rot[0, 0])),
                   "replan": False, "hold": stage == "settle", "contact_samples": env.contact_substep_samples,
                   "phase": stage}
        else:
            row = episode.step(chunk=chunk)
            row["phase"] = "hold" if row["hold"] else "act"
        trace.append({"step": step, **row})
        if reset_block is not None and step == reset_block.after_step:
            disturbance = reset_block.apply(env, trace[-1])
            earlier_recoveries = [chosen] if chosen else []
            earlier_continuations = [continued] if continued else []
            segment_start = step
            policy.reset()
            episode.hold_target = None
            tip = episode.observe()
            episode.images.append(episode.images[-1])
            episode.positions.append(rp.xy_to_board(tip[:2]).astype(np.float32))
            controller, chosen, continued = None, None, None
            reconnect_controller = None
            remaining = 0
    values = [row["coverage"] for row in trace]
    result = {"seed": seed, "condition": method, "steps": HORIZON, "trace": trace,
            "initial_state": episode.initial, "recovery": chosen,
            "recovery_failure": controller.failure if chosen else None,
            "hold90": metrics(values, .90), "hold95": metrics(values, .95),
            "peak_coverage": max(values), "final_coverage": values[-1],
            "policy_queries": sum(row["replan"] for row in trace),
            "elapsed_rollout_s": perf_counter() - start}
    if recovery_allowed is not None:
        result["blocked_recoveries"] = blocked
    if continuation is not None:
        result["continuation"] = continued
    if recontact is not None:
        result["recontact"] = reconnected
    if reset_block is not None:
        result["disturbance"] = disturbance
        result["pre_disturbance_recoveries"] = earlier_recoveries
        result["pre_disturbance_continuations"] = earlier_continuations
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=SEEDS, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= len(SEEDS[args.split]):
        parser.error("Invalid shard")
    root = args.root.resolve()
    if not read(root / "probe_summary.json")["train_gate"] or read(root / "selector_cv.json")["include_in_closed_loop"]:
        parser.error("This comparison requires a passed probe and geometry retained by scene-grouped validation")
    selection_sha = None
    if args.split == "confirmation":
        frozen = root / "selection.json"
        if read(frozen)["selected"] != "geometry":
            parser.error("No geometry method frozen after development")
        selection_sha = digest(frozen)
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
    seeds = list(SEEDS[args.split])[args.shard::args.shards]
    files = [Path(__file__), Path(ContactPush.target.__code__.co_filename),
             Path(candidates.__code__.co_filename), Path(Episode.step.__code__.co_filename),
             Path(rp.__file__), upstream / "src/panda_env.py", upstream / "src/models/act_plus.py",
             *sorted(Path(rp.__file__).parent.glob("robosuite_assets/*.xml"))]
    manifest = {"split": args.split, "shard": args.shard, "shards": args.shards,
                "methods": list(METHODS), "seeds": seeds, "steps": HORIZON, "weights_sha256": WEIGHT_SHA,
                "source_sha256": {p.name: digest(p) for p in files},
                "probe_summary_sha256": digest(root / "probe_summary.json"),
                "selector_cv_sha256": digest(root / "selector_cv.json"), "selection_sha256": selection_sha,
                "versions": {name: version(name) for name in ("mujoco", "robosuite", "torch", "numpy")},
                "gpu": torch.cuda.get_device_name()}
    out = root / args.split / f"shard{args.shard}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Run manifest changed")
    if not path.exists():
        write_json(path, manifest)
    policy = load_act(weight, torch.device("cuda"))
    env = CalibratedPandaPushT(offscreen=False, success_coverage=.90, view="dual",
                              proj_mode="aligned", servo_mode="calibrated")
    try:
        for seed in seeds:
            for method in METHODS:
                dest = out / f"{seed}_{method}.json.gz"
                if dest.exists():
                    continue
                row = run_episode(env, rp, policy, seed, method)
                write_json(dest, row)
                print(json.dumps({"seed": seed, "method": method, "recovery": bool(row["recovery"]),
                                  "final90": row["hold90"]["final"], "final95": row["hold95"]["final"]}),
                      flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()

