"""Run or audit the delivered Panda Push-T precision planner."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import mean
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np

from direct_approach import DirectApproachPlanner
import disturbance_portfolio as suite
from evaluate_escape import STEPS
import evaluate_precision_push as precision
from protocol import compact_xml, metrics, read, restore_disturbance, restore_initial, restore_mid_reset, write_json
from terminal_hold import TerminalHoldPlanner

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("clean", "reset150", "reset210")
METHODS = ("contact", "portfolio", "precision")
SMOKE = {"clean": (767000,), "reset150": (842000,), "reset210": (841317,)}


def make_simulators():
    sys.path.insert(0, str(ROOT / "simulator/PJ7_Task5_Improved_Delivery"))
    from src.panda_env import CalibratedPandaPushT, rp

    class CompactPanda(CalibratedPandaPushT):
        def _initialize_sim(self, xml_string=None):
            self._xml_processors.append(compact_xml)
            try:
                super()._initialize_sim(xml_string)
            finally:
                self._xml_processors.pop()

    rp.cv2.setNumThreads(1)
    options = dict(offscreen=False, view="dual", proj_mode="aligned", servo_mode="calibrated")
    return CompactPanda(**options), CompactPanda(**options), rp


def clean_baseline(env, fork, rp, seed):
    env.reset_scene(rp.scene_for(seed))
    xyz, rotation = env.block_pose()
    record = {"seed": seed, "status": "complete", "reset": {"after_step": 0},
              "initial_state": {"tip_xyz": env.tip_pos().tolist(), "block_xyz": xyz.tolist(),
                                "block_rotation": rotation.tolist()}}
    contact = suite.run_commands(env, [], TerminalHoldPlanner(fork, rp))
    alternate = None
    if suite.final_floor(contact) < .95:
        restore_initial(env, rp, record)
        alternate = suite.run_commands(env, [], DirectApproachPlanner(fork, rp))

    use_direct = suite.choose(contact, alternate)
    selected = contact
    if use_direct:
        restore_initial(env, rp, record)
        selected = precision.replay(env, alternate, [])
        suite.verify_replay({"seed": seed, "trace": alternate}, {"trace": selected}, STEPS)
    return {**record, "reference": contact, "actual": selected,
            "selected": "direct" if use_direct else "reference"}


def run_scene(env, fork, rp, group, seed):
    if group == "clean":
        baseline = clean_baseline(env, fork, rp, seed)
        restore = restore_initial
    elif group == "reset150":
        baseline = suite.evaluate(env, fork, rp, seed, "reset")
        restore = restore_mid_reset
    else:
        baseline = suite.evaluate(env, fork, rp, seed, "late_reset")
        restore = restore_disturbance
    if baseline["status"] != "complete":
        raise RuntimeError(f"Recorded test scene {group}/{seed} is no longer eligible.")
    detail = precision.evaluate(env, fork, rp, baseline, restore)
    selected = detail.pop("selected_trace") or baseline["actual"]
    return {"seed": seed, "group": group, "reset": baseline["reset"], "detail": detail,
            "traces": {"contact": baseline["reference"], "portfolio": baseline["actual"], "precision": selected}}


def summarize(rows):
    by_method = {}
    for method in METHODS:
        tracks = [row["coverage"][method] for row in rows]
        result = {"episodes": len(tracks), "mean_final_coverage": mean(track[-1] for track in tracks)}
        for threshold in (.90, .95):
            values = [metrics(track, threshold) for track in tracks]
            label = round(threshold * 100)
            result[f"process{label}"] = sum(row["success"] for row in values)
            result[f"final{label}"] = sum(row["final"] for row in values)
        by_method[method] = result
    return by_method


def run(args, groups):
    if args.group == "all" and args.seed:
        raise ValueError("Select one group when using --seed.")
    env, fork, rp = make_simulators()
    try:
        if env.sim.data._data.narena != 64 * 1024 * 1024:
            raise RuntimeError("Unexpected MuJoCo arena capacity.")
        for group in groups:
            reference = read(ROOT / "reference" / f"{group}.json.gz")
            frozen = {row["seed"]: row for row in reference["scenes"]}
            seeds = args.seed or (SMOKE[group] if args.mode == "smoke" else frozen)
            if unknown := set(seeds) - frozen.keys():
                raise ValueError(f"Seeds outside the frozen {group} test set: {sorted(unknown)}")
            boundary = reference["boundary"]
            rows = []
            directory = args.output / group
            directory.mkdir(parents=True, exist_ok=True)
            for seed in seeds:
                target = directory / f"{seed}.json.gz"
                saved = target.exists()
                record = read(target) if saved else run_scene(env, fork, rp, group, seed)
                if record["seed"] != seed or record["group"] != group:
                    raise ValueError(f"Existing output has a different seed or group: {target}")
                coverage = {key: [sample["coverage"] for sample in trace[boundary:]]
                            for key, trace in record["traces"].items()}
                for method, values in coverage.items():
                    np.testing.assert_allclose(values, frozen[seed]["coverage"][method], rtol=0, atol=1e-8,
                                               err_msg=f"{group}/{seed}/{method}")
                if not saved:
                    write_json(target, record)
                rows.append({"seed": seed, "coverage": coverage})
                print(f"{group}/{seed} verified" + (" (from existing output)" if saved else ""), flush=True)
            write_json(directory / "summary.json", summarize(rows))
    finally:
        env.close()
        fork.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "smoke", "run"))
    parser.add_argument("--group", choices=("all", *GROUPS), default="all")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    groups = GROUPS if args.group == "all" else (args.group,)
    if args.mode == "audit":
        for group in groups:
            reference = read(ROOT / "reference" / f"{group}.json.gz")
            print(group, json.dumps(summarize(reference["scenes"]), indent=2))
    elif args.output is None:
        parser.error("Provide --output for simulation runs.")
    else:
        run(args, groups)


if __name__ == "__main__":
    main()
