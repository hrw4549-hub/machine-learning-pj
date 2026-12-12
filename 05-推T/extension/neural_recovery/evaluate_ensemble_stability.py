"""Replay the frozen MLP/GRU ensemble on the prior clean-stability cohorts."""

import argparse
import json
from pathlib import Path
import sys

import torch

from evaluate import Policy
from evaluate_clean_stability import ROUNDS, digest, episode, make_env
from prepare_data import state, yaw

METHOD = "mlp_gru_stop"
CHECKPOINTS = {"mlp_mixture/step_012000.pt": "03b0e2fe757bb07c448f2370e86dfef9dd7afe454b7692d870dfc1edd09410a0",
               "gru_mixture/step_012000.pt": "f6224cdd32d8fa0b7b05ee230ba3a51adf2f434c169db8551e02fa56cbb1737d",
               "stop/stop.pt": "945efc9bfaea9133f71fea9e7b0f7d6a86f3fa1e7e0a6c46a48482c81e754294"}


def resolve_weight(runs: Path, rel: str) -> Path:
    for base in (runs, runs / "weights"):
        for cand in (base / rel, base / rel.replace("/", "_"), base / Path(rel).name):
            if cand.exists():
                return cand
    return runs / rel


class EnsembleActions:
    def __init__(self, runs):
        mlp, gru, stop = (resolve_weight(runs, path) for path in CHECKPOINTS)
        self.policy = Policy(mlp, 2, stop_checkpoint=stop, second_checkpoint=gru)

    def reset(self, env, rp, seed):
        self.policy.reset(seed)

    def action(self, env, rp, tick, tip, block, rotation):
        return self.policy.action(env, state(tip, block, yaw(rotation)))


def lock_protocol(args, read, write_json):
    parent = args.output / "protocol.json"
    prior = read(parent)
    if prior["rounds"] != ROUNDS or prior["disturbance"]:
        raise ValueError("Expected the four frozen clean cohorts.")
    from importlib.metadata import version

    if any(version(name) != value for name, value in prior["versions"].items()):
        raise ValueError("The runtime dependencies changed.")
    source = args.simulator / "simulator/PJ7_Task5/code/source"
    files = {"evaluator": Path(sys.modules[episode.__module__].__file__),
             "panda_env": args.peer / "src/panda_env.py", "physics": source / "robosuite_pusht.py",
             "metrics": args.simulator / "code/protocol.py"}
    files.update({p.name: p for p in source.glob("robosuite_assets/*.xml")})
    if any(digest(path) != prior["sources_sha256"][name] for name, path in files.items()):
        raise ValueError("A shared simulator or evaluator source changed.")
    weights = {name: digest(resolve_weight(args.output.parent, name)) for name in CHECKPOINTS}
    if weights != CHECKPOINTS:
        raise ValueError("The ensemble differs from the 91/79/91/74 historical run.")
    sources = {name: digest(Path(sys.modules[name].__file__))
               for name in ("evaluate", "alternatives", "mixture", "prepare_data")}
    settings = {"same_scenarios_as": digest(parent), "checkpoint_sha256": weights,
                "method": METHOD, "device": "cpu", "execute": 2, "stop_threshold": .963,
                "sources_sha256": {**sources, "runner": digest(Path(__file__))}}
    manifest = args.output / "ensemble_protocol.json"
    if manifest.exists():
        if read(manifest) != settings:
            raise ValueError("The ensemble protocol changed.")
    else:
        write_json(manifest, settings)
    return digest(manifest)


def run(args):
    sys.path.insert(0, str(args.simulator / "code"))
    from protocol import read, write_json

    protocol_hash = lock_protocol(args, read, write_json)
    if args.lock:
        return
    torch.set_num_threads(1)
    env, rp = make_env(args)
    try:
        policy = EnsembleActions(args.output.parent)
        groups = {"smoke": [767000]} if args.smoke else ROUNDS
        for group, seeds in groups.items():
            folder = args.output / group / METHOD
            folder.mkdir(parents=True, exist_ok=True)
            for seed in seeds[args.shard::args.shards]:
                path = folder / f"{seed}.json.gz"
                if path.exists():
                    row = read(path)
                    if (row["seed"], row["method"], row["protocol_sha256"]) != (seed, METHOD, protocol_hash):
                        raise ValueError(f"Wrong cached episode: {path}")
                else:
                    row = episode(env, rp, policy, seed, METHOD, protocol_hash)
                    write_json(path, row)
                print(group, seed, round(row["trace"][-1]["coverage"], 6), round(row["seconds"], 2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, default=Path(__file__).resolve().parent / "simulator")
    parser.add_argument("--peer", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= min(map(len, ROUNDS.values())):
        parser.error("Invalid shard.")
    run(args)

