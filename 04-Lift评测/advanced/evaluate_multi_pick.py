"""Pair fixed and yaw-aligned single-arm controllers on six-object pick-and-place."""
from __future__ import annotations

import argparse
import gzip
import json
from math import dist
from pathlib import Path
from statistics import median
import sys

sys.dont_write_bytecode = True
from evaluate_pick import APPROACH_STEPS, COLORS, HALF_SIZE, PICK_STEPS, TABLE_Z, MultiObjectPick, cv2, make_env, np, run
from evaluate_orientation import audit, paired_summary

SEEDS = tuple(range(776200, 776224))
SIZES_MM = ((92, 30), (100, 38), (44, 44), (88, 26), (78, 36), (62, 40))
PALETTE = (*COLORS, (.62, .33, .76, 1.), (.88, .54, .13, 1.), (.10, .62, .65, 1.))
PICK_XY = np.array([(x, y) for x in (-.24, -.10) for y in (-.185, 0., .185)])
DROP_XY = np.array([(x, y) for x in (.07, .21) for y in (-.185, 0., .185)])
PLACEMENT = .020
HOVER_STEPS = 72
STEPS_PER_OBJECT = PICK_STEPS - APPROACH_STEPS + HOVER_STEPS
MODES = ("fixed", "aligned")


class SixObjectPick(MultiObjectPick):
    object_label = "Object"

    def object_specs(self):
        return [((length / 2000, width / 2000, HALF_SIZE), color)
                for (length, width), color in zip(SIZES_MM, PALETTE)]

    def place_scene(self, seed):
        self.reset()
        random = np.random.default_rng(seed)
        xy = PICK_XY + random.uniform(-.010, .010, PICK_XY.shape)
        yaws = random.uniform(-np.pi, np.pi, len(self.cubes))
        for cube, point, yaw in zip(self.cubes, xy, yaws):
            joint = cube.joints[0]
            self.sim.data.set_joint_qpos(joint, [*point, TABLE_Z + HALF_SIZE + .001,
                                                np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)])
            self.sim.data.set_joint_qvel(joint, np.zeros(6))
        self.sim.forward()
        return DROP_XY.copy()


def write_row(path, row):
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as stream:
        json.dump(row, stream, allow_nan=False)
    temporary.replace(path)


def evaluate(output, seeds, video):
    cv2.setNumThreads(1)
    env = make_env(1, video, elongated=True, env_class=SixObjectPick)
    try:
        for seed in seeds:
            for mode in MODES:
                writer = None
                if video and seed == seeds[0] and mode == "aligned":
                    writer = cv2.VideoWriter(str(output / f"panda6_{seed}.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
                    if not writer.isOpened():
                        raise RuntimeError("Unable to open MP4 writer")
                try:
                    row = run(env, seed, writer, align_yaw=(mode == "aligned"), placement_tolerance=PLACEMENT,
                              approach_steps=HOVER_STEPS)
                finally:
                    if writer is not None:
                        writer.release()
                row.update({"mode": mode, "sizes_mm": [[*size, 44] for size in SIZES_MM], "placement_tol_m": PLACEMENT})
                write_row(output / f"{seed}_{mode}.json.gz", row)
                print(json.dumps({"seed": seed, "mode": mode, "success": row["success"],
                                  "objects": [int(t["success"]) for t in row["tasks"]]}), flush=True)
    finally:
        env.close()


def summarize(output, seeds):
    pairs = []
    n = len(SIZES_MM)
    for seed in seeds:
        pair = {"seed": seed}
        for mode in MODES:
            path = output / f"{seed}_{mode}.json.gz"
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                row = json.load(stream)
            assert row["seed"] == seed and row["mode"] == mode and row["placement_tol_m"] == PLACEMENT
            assert row["arms"] == 1 and row["steps"] == len(row["trace"]) == STEPS_PER_OBJECT * n
            assert [t["cube"] for t in row["tasks"]] == list(range(n)) and all(t["arm"] == 0 for t in row["tasks"])
            audit(row, mode, placement_tolerance=PLACEMENT)
            drift_before_pick = []
            for cube in range(n):
                before = [t["cube_xyz"][cube] for t in row["trace"] if t["cube"] < cube]
                start = row["initial_cube_xyz"][cube]
                drift_before_pick.append(1000 * max((dist(xyz[:2], start[:2]) for xyz in before), default=0.))
            pair[mode] = {key: val for key, val in row.items() if key != "trace"}
            pair[mode]["before_pick_max_drift_mm"] = drift_before_pick
        a, b = pair["fixed"], pair["aligned"]
        for key in ("initial_cube_xyz", "initial_cube_yaw_rad", "targets_xy", "sizes_mm", "steps"):
            assert a[key] == b[key], (seed, key)
        pairs.append(pair)
    stats = paired_summary(pairs, n)
    for mode in MODES:
        rows = [p[mode] for p in pairs]
        tasks = [t for row in rows for t in row["tasks"]]
        errors = [t["final_error_mm"] for t in tasks if t["success"]]
        stats["counts"][mode].update({"median_placement_error_mm": median(errors) if errors else None,
                                      "max_unpicked_drift_mm": max(max(row["before_pick_max_drift_mm"]) for row in rows),
                                      "successful_by_object": [sum(row["tasks"][i]["success"] for row in rows) for i in range(n)]})
    stats["protocol"] = {"arms": 1, "objects": n, "steps": STEPS_PER_OBJECT * n, "hover_steps": HOVER_STEPS,
                         "target_tolerance_mm": PLACEMENT * 1000,
                         "seed_range": list(seeds), "object_sizes_mm": [[*size, 44] for size in SIZES_MM]}
    (output / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in stats.items() if key != "results"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--video", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rollouts-only", action="store_true")
    mode.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        evaluate(args.output, args.seeds, args.video)
    if not args.rollouts_only:
        summarize(args.output, args.seeds)


if __name__ == "__main__":
    main()
