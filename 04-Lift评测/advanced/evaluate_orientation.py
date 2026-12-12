"""Compare fixed and object-aligned wrists in alternating Panda pick-and-place."""
from __future__ import annotations

import argparse
import gzip
from importlib.metadata import version
import json
from math import dist, pi
from pathlib import Path
from random import Random

from scipy.stats import binomtest

from evaluate_pick import HALF_SIZE, HOLD, LIFT, N_CUBES, TABLE_Z, cv2, make_env, run


SEEDS = tuple(range(774000, 774030))


def evaluate(output, seeds):
    cv2.setNumThreads(1)
    env = make_env(2, False, elongated=True)
    try:
        for seed in seeds:
            for mode in ("fixed", "aligned"):
                path = output / f"{seed}_{mode}.json.gz"
                row = run(env, seed, align_yaw=(mode == "aligned"))
                tmp = path.with_suffix(".tmp")
                with gzip.open(tmp, "wt", encoding="utf-8") as stream:
                    json.dump(row, stream, allow_nan=False)
                tmp.replace(path)
                print(json.dumps({"seed": seed, "condition": mode, "objects":
                                  [int(t["success"]) for t in row["tasks"]]}), flush=True)
    finally:
        env.close()


def summarize(output, seeds):
    results = []
    for seed in seeds:
        pair = {"seed": seed}
        for mode in ("fixed", "aligned"):
            with gzip.open(output / f"{seed}_{mode}.json.gz", "rt", encoding="utf-8") as stream:
                row = json.load(stream)
            assert row["seed"] == seed and row["steps"] == len(row["trace"]) == 597
            assert [t["arm"] for t in row["tasks"]] == [0, 1, 0]
            audit(row, mode)
            pair[mode] = {key: value for key, value in row.items() if key != "trace"}
        fixed, aligned = pair["fixed"], pair["aligned"]
        for key in ("initial_cube_xyz", "initial_cube_yaw_rad", "targets_xy", "steps"):
            assert fixed[key] == aligned[key], (seed, key)
        results.append(pair)
    summary = paired_summary(results, N_CUBES)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}))


def paired_summary(results, objects_per_scene):
    n = len(results)
    counts = {}
    for mode in ("fixed", "aligned"):
        counts[mode] = {"successful_episodes": sum(pair[mode]["success"] for pair in results),
                        "successful_lifts": sum(t["first_hold_step"] is not None for pair in results
                                                for t in pair[mode]["tasks"]),
                        "successful_objects": sum(t["success"] for pair in results for t in pair[mode]["tasks"])}
    deltas = [int(r["aligned"]["success"]) - int(r["fixed"]["success"]) for r in results]
    rng = Random(542)
    bootstrap = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(10000))
    up, down = deltas.count(1), deltas.count(-1)
    return {"episodes_per_condition": n, "objects_per_condition": n * objects_per_scene, "counts": counts,
               "paired_episode_effect": {"improved": up, "regressed": down, "delta_rate": (up - down) / n,
                                         "bootstrap_ci95": [bootstrap[250], bootstrap[9749]],
                                         "mcnemar_exact_p": binomtest(up, up + down).pvalue if up + down else 1.},
               "versions": {key: version(key) for key in ("mujoco", "robosuite", "numpy", "scipy")},
               "results": results}


def audit(row, mode, *, placement_tolerance=.035):
    for cube, task in enumerate(row["tasks"]):
        observed = task["observed_yaw_rad"]
        expected = (observed + pi / 2) % pi - pi / 2 if mode == "aligned" else 0.
        assert task["wrist_yaw_rad"] == expected
        lift = [step for step in row["trace"] if step["cube"] == cube and step["phase"] in ("lift", "transfer")]
        height = row["initial_cube_xyz"][cube][2] + LIFT
        hits = [step["grasped"] and step["cube_xyz"][cube][2] >= height for step in lift]
        first = next((lift[i]["step"] for i in range(HOLD - 1, len(lift)) if all(hits[i - HOLD + 1:i + 1])), None)
        goal = row["targets_xy"][cube]
        tail = [step["cube_xyz"][cube] for step in row["trace"][-HOLD:]]
        placed = all(dist(xyz[:2], goal) <= placement_tolerance and abs(xyz[2] - (TABLE_Z + HALF_SIZE)) <= .015
                     for xyz in tail)
        assert task["first_hold_step"] == first and task["placed"] == placed
        assert task["success"] == (first is not None and placed)
    assert row["success"] == all(t["success"] for t in row["tasks"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--rollouts-only", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    if args.rollouts_only and args.summary_only:
        parser.error("Select rollouts only or summary only")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        evaluate(args.output, args.seeds)
    if not args.rollouts_only:
        summarize(args.output, args.seeds)


if __name__ == "__main__":
    main()
