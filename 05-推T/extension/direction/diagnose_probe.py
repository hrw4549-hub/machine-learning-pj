"""Diagnostic geometry and contact statistics from archived branch probes."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import median
import sys

from experiment import FOLLOW, np, write_json
from fit_selector import collect_points, load_split


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def pose_diagnostic(rp, state, goal):
    xy = np.asarray(state["block_xyz"][:2])
    yaw = state["yaw"]
    actual = rp.measured_coverage(rp.tee_pieces(xy, rotation(yaw)), goal)
    translation = rp.measured_coverage(rp.tee_pieces(rp.CENTER, rotation(yaw)), goal)
    orientation = rp.measured_coverage(rp.tee_pieces(xy, rotation(rp.GOAL_YAW)), goal)
    fixes_xy, fixes_yaw = translation >= .95, orientation >= .95
    result = {
        (True, True): "either_ideal_correction_reaches95",
        (True, False): "only_translation_correction_reaches95",
        (False, True): "only_rotation_correction_reaches95",
        (False, False): "neither_alone_reaches95",
    }[(fixes_xy, fixes_yaw)]
    return {"result": result, "archive_coverage": state["coverage"], "planar_coverage": actual,
            "ideal_center_only": translation, "ideal_yaw_only": orientation,
            "position_error_mm": float(np.linalg.norm(xy - rp.CENTER) * 1000),
            "yaw_error_deg": float(abs((np.rad2deg(yaw - rp.GOAL_YAW) + 180) % 360 - 180))}


def motion_diagnostic(previous, branch):
    trace = branch["trace"]
    available = trace[:4]
    points = np.array([previous["block_xyz"][:2], *(t["block_xyz"][:2] for t in trace)])
    return {"first4_contact_samples": available[-1]["contact_samples"] - previous["contact_samples"],
            "contact_samples24": trace[-1]["contact_samples"] - previous["contact_samples"],
            "first4_block_motion_mm": float(np.linalg.norm(np.diff(points[:5], axis=0), axis=1).sum() * 1000),
            "block_motion24_mm": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum() * 1000)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    from src.panda_env import rp

    _, rows = load_split(args.probe, "probe")
    goal = rp.tee_pieces(rp.CENTER, rotation(rp.GOAL_YAW))
    sample = collect_points(rows)[:60]
    snapshots = []
    for case in sample:
        row = rows[case["seed"]]
        previous = row["baseline"]["trace"][case["step"] - 2]
        branches = row["cases"][case["case_index"]]["branches"]
        snapshots.append({"seed": case["seed"], "step": case["step"], "label": case["label"],
                          "geometry": pose_diagnostic(rp, previous, goal),
                          "motion": [motion_diagnostic(previous, b) for b in branches]})
    plateau = []
    for seed, row in rows.items():
        base = row["baseline"]
        if .90 <= base["peak_coverage"] < .95 and base["final_coverage"] >= .90:
            terminal = base["trace"][-1]
            plateau.append({"seed": seed, **pose_diagnostic(rp, terminal, goal)})
    results = {
        "points": snapshots,
        "plateau_episodes": plateau,
        "plateau_ideal_correction_counts": Counter(row["result"] for row in plateau),
        "snapshot_ideal_correction_counts": Counter(row["geometry"]["result"] for row in snapshots),
        "max_absolute_geometry_error": max(abs(x["geometry"]["planar_coverage"] -
                                               x["geometry"]["archive_coverage"]) for x in snapshots),
        "baseline_first4_contact": sum(x["motion"][0]["first4_contact_samples"] > 0 for x in snapshots),
        "baseline_first4_motion_mm_median": median(x["motion"][0]["first4_block_motion_mm"] for x in snapshots),
        "baseline_24_contact": sum(x["motion"][0]["contact_samples24"] > 0 for x in snapshots),
        "baseline_24_motion_mm_median": median(x["motion"][0]["block_motion24_mm"] for x in snapshots),
        "useful_with_first4_contact": sum(x["label"] > 0 and
                                         x["motion"][x["label"]]["first4_contact_samples"] > 0 for x in snapshots),
        "notes": "Ideal pose changes are planar geometry diagnostics only. Contact samples count controller substeps with contact.",
    }
    write_json(args.output, results)
    print({k: v for k, v in results.items() if k not in {"points", "plateau_episodes"}})


if __name__ == "__main__":
    main()
