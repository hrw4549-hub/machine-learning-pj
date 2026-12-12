"""Fit and audit a scene-grouped selector for physically executed contact candidates."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from contact_path import RIM, STAGING, rotation
from summarize_probe import load_results, summarize, write_json

REGULARIZATION = .03
FEATURES = ("coverage", "projected_gain", "forward_error", "lateral_error", "yaw_alignment",
            "route_length", "edge_fraction", "push_depth", "moment_arm")


def features(rp, plan, coverage):
    edge = plan["edge"]
    tangent = RIM[(edge + 1) % len(RIM)] - RIM[edge]
    local_normal = np.array([tangent[1], -tangent[0]]) / np.linalg.norm(tangent)
    direction = np.asarray(plan["direction"])
    yaw = np.arctan2(direction[1], direction[0]) - np.arctan2(local_normal[1], local_normal[0])
    contact = np.asarray(plan["end_xy"]) - (.004 + plan["push_m"] - STAGING) * direction
    block_origin = contact - rotation(yaw) @ np.asarray(plan["contact_local"])
    offset = rp.CENTER - block_origin
    yaw_error = (rp.GOAL_YAW - yaw + np.pi) % (2 * np.pi) - np.pi
    return [coverage, plan["projected_overlap"] - coverage,
            float(direction @ offset), float(np.linalg.det(np.stack([direction, offset]))),
            float(yaw_error * np.sign(plan["moment_arm_m"])), plan["approach_m"],
            plan["fraction"], plan["push_m"], plan["moment_arm_m"]]


def fit(examples):
    values = np.asarray([row["features"] for row in examples])
    label = np.asarray([row["usable"] for row in examples], dtype=float)
    center = values.mean(axis=0)
    scale = np.maximum(values.std(axis=0), 1e-8)
    design = np.column_stack((np.ones(len(values)), (values - center) / scale))

    def objective(coefficients):
        logits = design @ coefficients
        loss = (np.logaddexp(0., logits) - label * logits).mean()
        reg = REGULARIZATION * coefficients[1:]
        gradient = design.T @ (expit(logits) - label) / len(label)
        gradient[1:] += reg
        return loss + .5 * (coefficients[1:] @ reg), gradient

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return {"features": list(FEATURES), "mean": center.tolist(), "scale": scale.tolist(),
            "intercept": float(result.x[0]), "coefs": result.x[1:].tolist(), "l2": REGULARIZATION}


def rank(model, values):
    if model["features"] != list(FEATURES):
        raise ValueError("Unexpected selector feature list")
    return ((np.asarray(values) - model["mean"]) / model["scale"]) @ model["coefs"] + model["intercept"]


def select(rp, model, plans, coverage):
    return int(np.argmax(rank(model, [features(rp, plan, coverage) for plan in plans])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    from src.panda_env import rp

    rows = load_results(args.source)
    if not summarize(rows)["train_gate"]:
        raise ValueError("Physical branch evidence did not pass the predeclared training gate")
    groups = defaultdict(list)
    for seed, row in sorted(rows.items()):
        for case in row["cases"]:
            for index, branch in enumerate(case["pushes"]):
                groups[seed].append({"step": case["step"], "index": index,
                                     "plateau": case["plateau"],
                                     "end": branch["end_min10"], "usable": branch["usable"],
                                     "features": features(rp, branch["plan"], case["initial_coverage"])})
    outcomes = []
    for withheld, examples in groups.items():
        model = fit([example for seed, group in groups.items() if seed != withheld for example in group])
        cases = defaultdict(list)
        for row, score in zip(examples, rank(model, [r["features"] for r in examples])):
            cases[row["step"]].append({**row, "logit": float(score)})
        for step, branches in cases.items():
            picked = max(branches, key=lambda b: (b["logit"], -b["index"]))
            outcomes.append({"seed": withheld, "step": step, "plateau": picked["plateau"],
                             "geometry": branches[0], "learned": picked})
    stats = {}
    for key in ("geometry", "learned"):
        selected = [e[key] for e in outcomes]
        stats[key] = {"states": len(selected), "usable": sum(e["usable"] for e in selected),
                      "hold95": sum(e["end"] >= .95 for e in selected),
                      "below90": sum(e["end"] < .90 for e in selected)}
    passes = (stats["learned"]["usable"] >= stats["geometry"]["usable"] + 2
              and stats["learned"]["below90"] <= stats["geometry"]["below90"])
    model = fit([row for group in groups.values() for row in group])
    write_json(args.output / "selector.json", {**model, "passes_loo": passes})
    write_json(args.output / "selector_cv.json", {"source_scenes": len(groups), "statistics": stats,
                                                 "include_in_closed_loop": passes, "results": outcomes})
    print(stats, "include learned in closed loop:", passes)


if __name__ == "__main__":
    main()

