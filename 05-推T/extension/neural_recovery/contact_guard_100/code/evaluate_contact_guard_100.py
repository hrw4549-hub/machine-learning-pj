"""Confirm the frozen multi-time Push-T guard against learning-weighted recovery."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import torch

import contact_timing as timing
import contact_timing_guard as guard
import contact_transfer as fixed
from evaluate import Policy, STEPS
from evaluate_clean_stability import digest
from precision_transfer import OPENER, make_blend
from train_unified import known_tests

START = {150: 951000, 210: 952000}
STRATA = (13, 13, 13, 13, 12, 12, 12, 12)
SPAN = 64
MARGIN = .12
CHECKPOINT = "b2c96907f00ce1e7cf6b5e2e1c109f70714277d01e038a5a6cd2354ef93bb14a"


def directory(args):
    return args.runs / "contact_guard_100"


def protocol(args):
    source = guard.root(args)
    path = source / "head.pt"
    config = fixed.read(source / "selection.json")
    weights = digest(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if ((weights, config["checkpoint"], config["margin"]) != (CHECKPOINT, CHECKPOINT, MARGIN)
            or payload["hashes"] != guard.identity(args.runs)):
        raise ValueError("Expected the original frozen timing guard and base models.")
    simulator_files = ("code/contact_path.py", "code/disturbance_portfolio.py", "code/run_precision.py",
                       "code/simulation_state.py",
                       "simulator/PJ7_Task5_Improved_Delivery/src/panda_env.py",
                       "simulator/PJ7_Task5/code/source/robosuite_pusht.py")
    return {
        "checkpoints": {**payload["hashes"], "frozen_guard": weights},
        "selection": digest(source / "selection.json"),
        "experiment": digest(Path(__file__)),
        "simulator": {name: digest(args.simulator / name) for name in simulator_files},
        "seed_start": {str(k): v for k, v in START.items()},
        "strata": list(STRATA), "span": SPAN,
        "thresholds": [.90, .95], "hold_steps": 10, "ages": list(timing.AGES), "margin": MARGIN,
    }, payload


def freeze(args):
    frozen, _ = protocol(args)
    folder = directory(args)
    folder.mkdir(parents=True, exist_ok=True)
    plan = folder / "protocol.json"
    if plan.exists():
        if fixed.read(plan) != frozen:
            raise ValueError("The frozen experiment's dependencies changed.")
    else:
        fixed.write(plan, frozen)
    print(f"Frozen checkpoints and {sum(STRATA)} safe scenes per budget.", flush=True)


def locked(args):
    plan = directory(args) / "protocol.json"
    frozen, payload = protocol(args)
    if fixed.read(plan) != frozen:
        raise ValueError("Experiment differs from the frozen protocol.")
    return digest(plan), payload


def interval(boundary, stratum):
    start = START[boundary] + stratum * SPAN
    return range(start, start + SPAN)


def archived(folder, boundary, stratum):
    return folder / f"reset{boundary}-{stratum}.json.gz"


def collect(args):
    sys.path.insert(0, str(args.simulator.resolve() / "code"))
    from protocol import write_json
    from run_precision import make_simulators
    from simulation_state import LocalPreview

    checksum, payload = locked(args)
    path = archived(directory(args), args.boundary, args.stratum)
    if path.exists():
        print(f"Already complete: {path.name}", flush=True)
        return
    risk = timing.TimingValue().eval()
    risk.load_state_dict(payload["model"])
    timing.pick = guard.selector(guard.previous_model(args.runs))
    opener = Policy(args.runs / OPENER, 2)
    blend = make_blend(args.runs, STEPS - args.boundary)
    env, fork, rp = make_simulators()
    copier = LocalPreview(fork)
    attempts, found = [], 0
    target = STRATA[args.stratum]
    try:
        for seed in interval(args.boundary, args.stratum):
            trace = timing.trial(env, fork, copier, rp, opener, blend, seed, args.boundary, risk, None, MARGIN)
            attempts.append({"seed": seed, "trial": trace})
            if trace is not None:
                found += 1
            print(seed, "safe" if trace is not None else "ineligible", f"{found}/{target}", flush=True)
            if found == target:
                break
    finally:
        env.close()
        fork.close()
    if found != target:
        raise ValueError(f"Stratum {args.stratum} has {found} safe resets, expected {target}.")
    write_json(path, {"boundary": args.boundary, "stratum": args.stratum, "protocol": checksum,
                      "attempts": attempts})


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def median_completion(rows, method, threshold):
    steps = []
    for entry in rows.values():
        trace = entry["baseline"]
        if method == "new" and (changed := entry["outputs"].get("adaptive")):
            trace = timing.with_prefix(trace, changed["age"], changed)
        for i in range(10, len(trace["coverage"]) + 1):
            if min(trace["coverage"][i - 10:i]) >= threshold:
                steps.append(i)
                break
    return steps


def summarize(args):
    from statistics import median

    checksum, _ = locked(args)
    folder = directory(args)
    used = known_tests(args.runs)
    prior = [*guard.TEST.values(), *(x for phases in timing.PROTOCOL.values() for x in phases.values()),
             *(x for phases in fixed.PROTOCOL.values() for x in phases.values())]
    for start, size in prior:
        used.update(range(start, start + size))
    groups, audit = {}, {}
    for boundary in START:
        rows, rejected = {}, []
        budget = STEPS - boundary
        for stratum, quota in enumerate(STRATA):
            raw = read(archived(folder, boundary, stratum))
            if (raw["boundary"], raw["stratum"], raw["protocol"]) != (boundary, stratum, checksum):
                raise ValueError("Mismatched stratum or protocol.")
            prefix = interval(boundary, stratum)
            attempts = raw["attempts"]
            if ([r["seed"] for r in attempts] != list(prefix[:len(attempts)])
                    or not attempts or attempts[-1]["trial"] is None):
                raise ValueError("Expected the first safe scenes in the frozen seed range.")
            before = len(rows)
            for entry in attempts:
                seed, row = entry["seed"], entry["trial"]
                if seed in used:
                    raise ValueError(f"Duplicated scenario: {seed}.")
                used.add(seed)
                if row is None:
                    rejected.append(seed)
                    continue
                timing.trace(row["baseline"], budget)
                if row["decisions"] or not set(row["outputs"]) <= {"adaptive"}:
                    raise ValueError("Inferring the guard must use only the selected branch.")
                if chosen := row["outputs"].get("adaptive"):
                    age, mode = chosen["age"], chosen["mode"]
                    if age not in timing.AGES or mode not in (1, 2, 3):
                        raise ValueError("Unexpected intervention.")
                    timing.trace(chosen, budget - age)
                rows[seed] = row
            if len(rows) - before != quota:
                raise ValueError("Incorrect safe reset quota.")
        if len(rows) != 100:
            raise ValueError("Expected 100 paired scenes.")
        result = timing.aggregate(rows, lambda row: row["outputs"].get("adaptive"))
        for name in ("base", "new"):
            completed = {k: median_completion(rows, name, k / 100) for k in (90,95)}
            result[name]["median_first"] = {k: median(steps) if steps else None for k, steps in completed.items()}
        groups[str(budget)] = result
        audit[str(budget)] = {
            "accepted": list(rows), "rejected": rejected,
            "files": {str(i): digest(archived(folder, boundary, i)) for i in range(len(STRATA))}}
    output = {"protocol": checksum, "groups": groups, "audit": audit}
    fixed.write(folder / "paired.json", output)
    print(json.dumps({k: {name: part[name] for name in ("n", "base", "new", "paired", "times")}
                      for k, part in groups.items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "collect", "summarize"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, required=True)
    parser.add_argument("--boundary", type=int, choices=START)
    parser.add_argument("--stratum", type=int, choices=range(len(STRATA)))
    args = parser.parse_args()
    if args.action == "collect" and (args.boundary is None or args.stratum is None):
        parser.error("Collection requires a reset boundary and stratum.")
    torch.set_num_threads(1)
    {"freeze": freeze, "collect": collect, "summarize": summarize}[args.action](args)
