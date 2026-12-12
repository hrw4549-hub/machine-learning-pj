"""Freeze, replay, and score a shared Panda Push-T reset at any episode step."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import sys

import torch

from evaluate import Policy, STEPS, run_episode, summarize
from evaluate_clean_stability import digest
from evaluate_ensemble_stability import CHECKPOINTS, resolve_weight
from recovery_blend import PROFILES, RecoveryBlend, head, make_base

OPENER = "directional/step_007000.pt"
PROFILE = "margin06"


def freeze(args, env, rp):
    from disturbance_portfolio import intervention
    from evaluate import state, yaw
    from protocol import write_json

    args.scenes.mkdir(parents=True, exist_ok=True)
    manifest = args.scenes / "cohort.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    checkpoint = resolve_weight(args.runs, OPENER)
    opener = Policy(checkpoint, 2)
    accepted, rejected = [], []
    for seed in range(args.start, args.start + 4 * args.count + 100):
        env.reset_scene(rp.scene_for(seed))
        initial, angle = (item.copy() for item in env.block_pose())
        opener.reset(seed)
        prefix = []
        for _ in range(args.boundary):
            block, rotation = env.block_pose()
            pose = state(env.tip_pos(), block, yaw(rotation))
            target = env.execute_xy(opener.action(env, pose))
            prefix.append({"target_xy": target.tolist(), "tip_xyz": env.tip_pos().tolist(),
                           "block_xyz": env.block_pose()[0].tolist(), "coverage": float(env.coverage())})
        event = intervention(env, rp, initial, angle, prefix)
        if event is None:
            rejected.append(seed)
            continue
        reset = event.apply(env, prefix[-1])
        filename = f"reset{args.boundary}-{seed}.json.gz"
        write_json(args.scenes / filename, {"seed": seed, "prefix": prefix, "reset": reset})
        accepted.append(seed)
        print(seed, len(accepted), flush=True)
        if len(accepted) == args.count:
            write_json(manifest, {"boundary": args.boundary, "accepted": accepted, "rejected": rejected,
                                  "checkpoint_sha256": digest(checkpoint), "execute": 2})
            return
    raise ValueError("Could not obtain the requested number of safe resets.")


def replay(args, env, rp):
    from protocol import read, write_json
    from simulation_state import ResetBlock

    manifest = read(args.manifest)
    boundary = int(manifest["boundary"])
    if not 0 < boundary < STEPS:
        raise ValueError("The reset must occur inside the episode.")
    if manifest["checkpoint_sha256"] != digest(resolve_weight(args.runs, OPENER)) or manifest["execute"] != 2:
        raise ValueError("Wrong opening checkpoint or execution setting.")
    seeds = manifest["accepted"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("The cohort must contain unique scene seeds.")
    seeds = seeds[:args.limit][args.shard::args.shards]
    if not seeds:
        raise ValueError("Empty evaluation shard.")
    if {name: digest(resolve_weight(args.runs, name)) for name in CHECKPOINTS} != CHECKPOINTS:
        raise ValueError("The ensemble weights have changed.")
    path = resolve_weight(args.runs, "blend/head.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["models_sha256"] != CHECKPOINTS:
        raise ValueError("The learned head requires different ensemble weights.")
    scorer = head().eval()
    scorer.load_state_dict(payload["model"])
    baseline = make_base(args.runs)
    policy = RecoveryBlend(args.runs, scorer, PROFILES[PROFILE], STEPS - boundary)
    methods = (("weighted", policy),) if args.weighted_only else (("base", None), ("weighted", policy))
    outputs = {name: {"episodes": [], "traces": {}} for name, _ in methods}
    started = perf_counter()
    archives = {}
    for seed in seeds:
        archive = args.manifest.parent / f"reset{boundary}-{seed}.json.gz"
        row = read(archive)
        if (row["seed"], len(row["prefix"]), row["reset"]["after_step"]) != (seed, boundary, boundary):
            raise ValueError(f"Invalid frozen reset archive for {seed}")
        archives[str(seed)] = digest(archive)
        for name, recovery in methods:
            episode, trace = run_episode(env, rp, ResetBlock, baseline, seed, archive, recovery)
            episode["blend_mode"] = recovery.mode if recovery else 0
            outputs[name]["episodes"].append(episode)
            outputs[name]["traces"][str(seed)] = trace
        print(seed, *(item["episodes"][-1]["final90"] for item in outputs.values()), flush=True)
    record = {"boundary": boundary, "remaining": STEPS - boundary, "scenes_sha256": digest(args.manifest),
              "archive_sha256": archives, "profile": PROFILE, "checkpoint_sha256": digest(path),
              "models": CHECKPOINTS, "elapsed_seconds": perf_counter() - started,
              **outputs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, record)
    print(json.dumps({name: summarize(part["episodes"]) for name, part in outputs.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, default=Path(__file__).resolve().parent / "simulator")
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("freeze")
    create.add_argument("--scenes", type=Path, required=True)
    create.add_argument("--boundary", type=int, required=True)
    create.add_argument("--start", type=int, required=True)
    create.add_argument("--count", type=int, required=True)
    score = sub.add_parser("replay")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--shards", type=int, default=1)
    score.add_argument("--shard", type=int, default=0)
    score.add_argument('--limit', type=int)
    score.add_argument('--weighted-only', action='store_true')
    args = parser.parse_args()
    if args.action == "freeze" and not (0 < args.boundary < STEPS and args.count > 0):
        parser.error("Invalid reset boundary or cohort size.")
    if args.action == "replay" and not 0 <= args.shard < args.shards:
        parser.error("Invalid shard.")
    sys.path.insert(0, str(args.simulator.resolve() / "code"))
    from run_precision import make_simulators

    torch.set_num_threads(1)
    env, spare, rp = make_simulators()
    try:
        (freeze if args.action == "freeze" else replay)(args, env, rp)
    finally:
        env.close()
        spare.close()


if __name__ == "__main__":
    main()

