"""Compare neural Push-T controllers on fixed, disjoint Panda 3D scenarios."""
from __future__ import annotations

import argparse
from collections import deque
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import numpy as np
import torch

from act import ACT, DirectionalACT
from alternatives import ARCHITECTURES, build_model
from mixture import SCALE, StopNet, inputs as mixture_inputs, rotate
from prepare_data import features, load, state, validation_seed, yaw
from train import ACTION_SCALE
from unified_gru import UnifiedPolicy

STEPS = 300
GROUPS = ("clean", "reset150", "reset210")
ARCHIVES = {"reset150": "task5-reset-150-100-run", "reset210": "task5-late-reset-100-run"}
SEED_REPORT = {"reset150": "reset_150_100_summary.json", "reset210": "late_reset_100_summary.json"}
REPLICATION_SPLITS = {
    "replication": (866000, 40, "replication_scenes"),
    "extended": (867000, 60, "extended_scenes"),
    "recovery_test": (869000, 50, "recovery_test_scenes"),
    "router_test": (874000, 50, "router_test_scenes"),
    "single_test": (877000, 50, "single_test_scenes"),
    "entry_test": (881000, 50, "entry_test_scenes"),
    "entry_short_confirm": (883000, 40, "entry_short_confirm_scenes"),
    "finish_test": (887000, 50, "finish_test_scenes"),
    "rescue_test": (894000, 60, "rescue_test_scenes"),
    "blend_test": (899000, 50, "blend_test_scenes"),
    "specialist_test": (906000, 50, "specialist_test_scenes"),
    "budget_test": (916000, 50, "budget_test_scenes"),
}


class Policy:
    def __init__(self, checkpoint, execute, selector=None, stop_checkpoint=None, second_checkpoint=None, gain=1.):
        if gain != 1. and stop_checkpoint is None:
            raise ValueError("Adaptive recovery gain requires the coverage prediction network.")
        self.gain = gain
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        architecture = payload["config"].get("architecture", "cvae")
        self.mixture = architecture in ARCHITECTURES
        self.history = deque(maxlen=payload["config"].get("history", 2))
        if self.mixture:
            self.model = build_model(payload["config"]["width"], architecture)
        else:
            model_class = DirectionalACT if architecture == "directional" else ACT
            self.model = model_class(width=payload["config"]["width"])
        self.model.load_state_dict(payload["model"])
        self.model.eval()
        self.second_model = None
        if second_checkpoint:
            if not self.mixture:
                raise ValueError("Ensembling requires action mixture checkpoints.")
            extra = torch.load(second_checkpoint, map_location="cpu", weights_only=True)
            if extra["config"].get("history", 2) != self.history.maxlen:
                raise ValueError("Ensembled models need the same observation history.")
            self.second_model = build_model(extra["config"]["width"], extra["config"]["architecture"])
            self.second_model.load_state_dict(extra["model"])
            self.second_model.eval()
            if not torch.equal(self.model.anchors, self.second_model.anchors):
                raise ValueError("Ensembled models need the same action prototypes.")
        self.execute = execute
        self.selector = selector
        self.previous = None
        self.pending = deque()
        self.stop = None
        self.stopped_target = None
        if stop_checkpoint:
            self.stop = StopNet().eval()
            self.stop.load_state_dict(torch.load(stop_checkpoint, map_location="cpu", weights_only=True)["stop"])

    def reset(self, seed):
        self.previous = None
        self.history.clear()
        self.pending.clear()
        self.stopped_target = None
        if self.selector:
            self.selector.reset(seed)

    @torch.inference_mode()
    def action(self, env, pose, *, gru_weight=.5, adapt_mixture=None):
        self.history.append(pose)
        confidence = 1.
        if self.stop:
            confidence = float(self.stop.overlap(torch.from_numpy(StopNet.pose_features(pose[2:]))))
            if confidence >= .963:
                if self.stopped_target is None:
                    self.stopped_target = pose[:2].copy()
                self.previous = pose
                self.pending.clear()
                return self.stopped_target
            self.stopped_target = None
        if not self.pending:
            if self.selector:
                targets = self.selector.choose(env, self.model, pose, self.previous)
            else:
                past = pose if self.previous is None else self.previous
                pair = np.stack((past, pose))[None]
                if self.mixture:
                    pad = [self.history[0]] * (self.history.maxlen - len(self.history))
                    history = np.stack([*pad, *self.history])[None]
                    obs = torch.from_numpy(mixture_inputs(history))
                    chunks, scores = self.model(obs)
                    if self.second_model:
                        alternatives, support = self.second_model(obs)
                        if gru_weight == .5:
                            chunks = (chunks + alternatives) * .5
                            scores = scores + support
                        else:
                            mlp_weight = 1. - gru_weight
                            chunks = mlp_weight * chunks + gru_weight * alternatives
                            scores = mlp_weight * scores + gru_weight * support
                    if adapt_mixture is not None:
                        chunks, scores = adapt_mixture(chunks, scores)
                    chunk = chunks[0, scores[0].argmax()].numpy()
                    targets = rotate(chunk / SCALE, pose[4]) + pose[:2]
                else:
                    chunk, _ = self.model(torch.from_numpy(features(pair).astype(np.float32)))
                    targets = chunk[0].numpy() / ACTION_SCALE + pose[:2]
                targets = np.clip(targets, -.223, .223)
            self.pending.extend(targets[:self.execute])
        self.previous = pose
        target = self.pending.popleft()
        if self.gain != 1. and confidence < .90:
            target = np.clip(pose[:2] + self.gain * (target - pose[:2]), -.223, .223)
        if self.selector:
            self.selector.held_target = target
        return target


def fixed_scenes(args, group):
    if args.split in REPLICATION_SPLITS:
        base, count, folder = REPLICATION_SPLITS[args.split]
        start = base + 200 * GROUPS.index(group)
        if group == "clean":
            return [(seed, None) for seed in range(start, start + count)]
        directory = args.archives / "task5-independent-act" / folder
        payload = json.loads((directory / f"{group}.json").read_text(encoding="utf-8"))
        accepted = payload["accepted"]
        if (payload["boundary"] != int(group.removeprefix("reset")) or
                len(accepted) != count or len(set(accepted)) != count or
                not all(start <= seed < start + 200 for seed in accepted)):
            raise ValueError(f"Invalid replication set: {group}")
        return [(seed, directory / f"{group}-{seed}.json.gz") for seed in accepted]
    if args.split == "test":
        if group == "clean":
            return [(seed, None) for seed in range(767000, 767100)]
        report = args.archives.parent / "05-推T/extension/independent/results/2026-12-04" / SEED_REPORT[group]
        rows = json.loads(report.read_text(encoding="utf-8"))["scenes"]
        return [(row["seed"], args.archives / ARCHIVES[group] / f"{row['seed']}.json.gz") for row in rows]
    if group == "clean":
        return [(seed, None) for seed in range(843000, 843100) if validation_seed(seed)][:16]

    folder = args.archives / "task5-disturbance-portfolio/holdout"
    pattern = "reset_*.json.gz" if group == "reset150" else "late_reset_*.json.gz"
    candidates = []
    for path in sorted(folder.glob(pattern)):
        seed = int(path.stem.split("_")[-1].split(".")[0])
        if validation_seed(seed) and load(path)["status"] == "complete":
            candidates.append((seed, path))
    if group == "reset150":
        # Include randomized offsets as a separate validation source.
        folder = args.archives / "task5-terminal-v2/holdout"
        for path in sorted(folder.glob("*_terminal.json.gz")):
            seed = int(path.name.split("_")[0])
            if validation_seed(seed):
                candidates.append((seed, path))
    else:
        folder = args.archives / "task5-late-reset/precision-evaluation-input"
        for path in sorted(folder.glob("*.json.gz")):
            seed = int(path.name.split("_")[-1].split(".")[0])
            if validation_seed(seed):
                candidates.append((seed, path))
    return candidates[:16]


def restore(env, block_cls, initial, record):
    event = record.get("reset") or record.get("disturbance")
    boundary = event["after_step"]
    trace = record.get("prefix") or record.get("actual") or record.get("trace")
    for sample in trace[:boundary]:
        env.execute_xy(sample["target_xy"])
    initial_pos, initial_rot = initial
    exact = np.allclose(initial_pos, event["block_after"], rtol=0, atol=1e-8)
    xyz, rotation = (initial_pos, initial_rot) if exact else (event["block_after"], event["rotation_after"])
    old = trace[boundary - 1]
    np.testing.assert_allclose(env.tip_pos(), old["tip_xyz"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(env.block_pose()[0], old["block_xyz"], atol=1e-8, rtol=0)
    restored = block_cls(tuple(xyz), tuple(map(tuple, rotation)), tuple(event["offset_xy"]), boundary).apply(env, old)
    np.testing.assert_allclose(restored["coverage_after"], event["coverage_after"], atol=1e-8, rtol=0)
    return boundary


class IneligibleReset(ValueError):
    pass


def run_episode(env, rp, block_cls, policy, seed, archive, recovery=None, *, self_boundary=0):
    env.reset_scene(rp.scene_for(seed))
    block, rotation = (x.copy() for x in env.block_pose())
    boundary = 0
    if archive is not None:
        if self_boundary:
            raise ValueError("Use either a shared prefix or a self-generated prefix.")
        boundary = restore(env, block_cls, (block, rotation), load(archive))
        if recovery is not None:
            policy = recovery
    elif self_boundary:
        from disturbance_portfolio import intervention

        policy.reset(seed)
        for _ in range(self_boundary):
            point, rot = env.block_pose()
            env.execute_xy(policy.action(env, state(env.tip_pos(), point, yaw(rot))))
        event = intervention(env, rp, block, rotation, range(self_boundary))
        if event is None:
            raise IneligibleReset(f"Cannot safely reset scene {seed} at {self_boundary}.")
        event.apply(env, {"block_xyz": env.block_pose()[0].tolist(), "coverage": float(env.coverage())})
        boundary = self_boundary
    policy.reset(seed)
    if isinstance(policy, UnifiedPolicy):
        policy.set_budget(STEPS - boundary)
    values, trace = [], []
    initial_contact = env.contact_substep_samples
    started = perf_counter()
    for tick in range(boundary + 1, STEPS + 1):
        point, rotation = env.block_pose()
        tip = env.tip_pos()
        target = env.execute_xy(policy.action(env, state(tip, point, yaw(rotation))))
        cover = float(env.coverage())
        values.append(cover)
        trace.append({"step": tick, "target_xy": target.tolist(), "tip_xyz": env.tip_pos().tolist(),
                      "block_xyz": env.block_pose()[0].tolist(), "coverage": cover,
                      "learned_hold": policy.stopped_target is not None})
    result = {"seed": seed, "boundary": boundary, "last_coverage": values[-1], "max_coverage": max(values),
              "contact": env.contact_substep_samples > initial_contact, "seconds": perf_counter() - started}
    for threshold in (.90, .95):
        streak, first = 0, None
        for index, coverage in enumerate(values, 1):
            streak = streak + 1 if coverage >= threshold else 0
            if streak == 10 and first is None:
                first = index
        label = round(100 * threshold)
        result.update({f"process{label}": first is not None, f"final{label}": streak >= 10,
                       f"first{label}": first})
    return result, trace


def summarize(rows):
    return {"n": len(rows), **{key: sum(row[key] for row in rows) for key in
                               ("process90", "process95", "final90", "final95", "contact")},
            "mean_final": mean(row["last_coverage"] for row in rows),
            "mean_peak": mean(row["max_coverage"] for row in rows),
            "mean_seconds": mean(row["seconds"] for row in rows)}


def run(args):
    torch.set_num_threads(1)
    sys.path.insert(0, str(args.simulator_package.resolve() / "code"))
    from run_precision import make_simulators
    from simulation_state import ResetBlock

    env, fork, rp = make_simulators()
    selector = None
    if args.candidates:
        try:
            from preview import PhysicsSelector
        except ImportError as exc:
            raise RuntimeError(
                "Legacy --candidates physics preview module is not bundled; use --candidates 0 for mixture/recovery checkpoints."
            ) from exc

        selector = PhysicsSelector(fork, rp, args.candidates, refine=args.refine)
    if args.unified_gru:
        if (args.candidates or args.stop_checkpoint or args.second_checkpoint
                or args.recovery_checkpoint or args.recovery_second_checkpoint
                or args.recovery_execute or args.recovery_gain != 1.):
            raise ValueError("The unified GRU uses one checkpoint and internal recovery conditioning.")
        policy = UnifiedPolicy(args.checkpoint, args.execute)
    else:
        policy = Policy(args.checkpoint, args.execute, selector, args.stop_checkpoint, args.second_checkpoint)
    if args.candidates and (policy.mixture or policy.stop):
        raise ValueError("Physics screening is only supported by the original ACT models.")
    recovery = recovery_config = None
    if args.recovery_checkpoint or args.recovery_second_checkpoint or args.recovery_execute or args.recovery_gain != 1.:
        if args.candidates:
            raise ValueError("The recovery branch uses direct neural actions.")
        first = args.recovery_checkpoint or args.checkpoint
        second = args.recovery_second_checkpoint or args.second_checkpoint
        execute = args.recovery_execute or args.execute
        recovery = Policy(first, execute, stop_checkpoint=args.stop_checkpoint, second_checkpoint=second,
                          gain=args.recovery_gain)
        recovery_config = {"checkpoint_sha256": sha256(first.read_bytes()).hexdigest(),
                           "second_sha256": sha256(second.read_bytes()).hexdigest() if second else None,
                           "execute": execute,
                           "trigger": "known_reset_event"}
        if args.recovery_gain != 1.:
            recovery_config["gain_below_predicted_90"] = args.recovery_gain
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        for group in (GROUPS if args.group == "all" else (args.group,)):
            scenes = fixed_scenes(args, group)[args.shard::args.shards]
            if args.limit:
                scenes = scenes[:args.limit]
            rows, traces = [], {}
            for index, (seed, archive) in enumerate(scenes, 1):
                row, trace = run_episode(env, rp, ResetBlock, policy, seed, archive, recovery)
                rows.append(row)
                traces[str(seed)] = trace
                if index % 10 == 0 or index == len(scenes):
                    print(args.split, group, index, summarize(rows), flush=True)
            if not rows:
                raise ValueError(f"No scenarios selected for {group}.")
            suffix = f"-{args.shard}" if args.shards > 1 else ""
            path = args.output / f"{group}{suffix}.json.gz"
            payload = {"group": group, "split": args.split, "execute": args.execute, "candidates": args.candidates,
                       "refine": args.refine,
                       "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
                       "stop_sha256": sha256(args.stop_checkpoint.read_bytes()).hexdigest() if args.stop_checkpoint else None,
                       "second_sha256": sha256(args.second_checkpoint.read_bytes()).hexdigest() if args.second_checkpoint else None,
                       "summary": summarize(rows), "episodes": rows, "traces": traces}
            if recovery_config:
                payload["recovery"] = recovery_config
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                json.dump(payload, stream, allow_nan=False)
    finally:
        env.close()
        fork.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--simulator-package", type=Path, default=Path(__file__).resolve().parent / "simulator")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test", *REPLICATION_SPLITS), default="validation")
    parser.add_argument("--group", choices=("all", *GROUPS), default="all")
    parser.add_argument("--execute", type=int, choices=(1, 2, 3, 4, 5, 6), default=2)
    parser.add_argument("--candidates", type=int, choices=(0, 4, 8, 12), default=0)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--stop-checkpoint", type=Path)
    parser.add_argument("--second-checkpoint", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--unified-gru", action="store_true")
    parser.add_argument("--recovery-checkpoint", type=Path)
    parser.add_argument("--recovery-second-checkpoint", type=Path)
    parser.add_argument("--recovery-execute", type=int, choices=range(1, 9))
    parser.add_argument("--recovery-gain", type=float, choices=(1., 1.2), default=1.)
    parser.add_argument("--shards", type=int, default=1)
    arguments = parser.parse_args()
    if not 0 <= arguments.shard < arguments.shards:
        parser.error("Invalid shard.")
    run(arguments)
