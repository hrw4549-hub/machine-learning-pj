"""Check the direction probe, fit a three-way selector, and verify paired evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
from random import Random
from statistics import mean
import sys

from experiment import ANGLES, FOLLOW, SEEDS, digest, metrics, np, read, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import contrast


def load_split(root, split):
    manifests = sorted(root.glob("shard*/run.json"))
    if not manifests:
        raise ValueError(f"No shards in {root}")
    identity = None
    rows = {}
    for path in manifests:
        run = read(path)
        assert run["split"] == split
        assert run["seeds"] == list(SEEDS[split])[run["shard"]::run["shards"]]
        common = {k: v for k, v in run.items() if k not in {"shard", "seeds"}}
        assert identity is None or common == identity
        identity = common
        for seed in run["seeds"]:
            assert seed not in rows
            row = read(path.parent / f"{seed}.json.gz")
            assert row["seed"] == seed
            rows[seed] = row
    assert len(manifests) == identity["shards"]
    assert set(rows) == set(SEEDS[split])
    return identity, rows


def collect_points(rows):
    points = []
    for seed, row in sorted(rows.items()):
        for index, case in enumerate(row["cases"]):
            snap = case["snapshot"]
            branches = case["branches"]
            assert case["replay_verified"] and tuple(x["angle"] for x in branches) == ANGLES
            assert .90 <= snap["initial_coverage"] < .955
            origin = row["baseline"]["trace"][snap["step"] - 2]
            assert origin["coverage"] == snap["initial_coverage"]
            start = snap["step"] - 1
            assert row["baseline"]["trace"][start]["replan"]
            assert branches[0]["trace"] == row["baseline"]["trace"][start:start + FOLLOW]
            score = []
            for b in branches:
                seq = [x["coverage"] for x in b["trace"]]
                assert len(seq) == FOLLOW and all(math.isfinite(x) and 0 <= x <= 1 for x in seq)
                assert b["end_min10"] == min(seq[-10:]) and b["min_all24"] == min(seq)
                score.append(min(seq[-10:]))
            best = max((i for i in (1, 2) if score[i] >= .90 and score[i] - score[0] >= .02),
                       key=lambda i: score[i], default=0)
            points.append({"seed": seed, "case_index": index, "step": snap["step"],
                           "initial_coverage": snap["initial_coverage"], "score": score, "label": best,
                           "min_all24": [b["min_all24"] for b in branches],
                           "position_error_mm": snap["position_error_mm"],
                           "yaw_error_deg": snap["yaw_error_deg"], "features": snap["features"]})
    return sorted(points, key=lambda p: (p["case_index"], p["seed"]))


def probe_summary(rows):
    points = collect_points(rows)
    sample = points[:60]
    assert sample
    eligible = [x for x in sample if x["label"]]
    n = len(sample)
    scenes = len({p["seed"] for p in sample})
    outcomes = {}
    for index, angle in enumerate(ANGLES[1:], 1):
        outcomes[str(angle)] = {
            "mean_difference": mean(p["score"][index] - p["score"][0] for p in sample),
            "improved_2pp_and_held90": sum(p["score"][index] - p["score"][0] >= .02
                                          and p["score"][index] >= .90 for p in sample),
            "worsened_2pp": sum(p["score"][index] - p["score"][0] <= -.02 for p in sample),
            "dropped_below90_at_any_step": sum(p["min_all24"][index] < .90 for p in sample),
        }
    return {"scenes_run": len(rows), "available_points": len(points), "sampled_points": n,
            "sampled_scenes": scenes, "useful_points": len(eligible), "useful_fraction": len(eligible) / n,
            "useful_scenes": len({p["seed"] for p in eligible}),
            "baseline_dipped_below90": sum(p["min_all24"][0] < .90 for p in sample),
            "oracle_mean_gain": mean(p["score"][p["label"]] - p["score"][0] for p in sample),
            "passed": n >= 40 and scenes >= 20 and 5 * len(eligible) >= n,
            "direction_stats": outcomes,
            "points": [{k: v for k, v in p.items() if k != "features"} for p in sample]}


class DirectionSelector:
    def __init__(self, model):
        self.offset = np.asarray(model["offset"])
        self.scale = np.asarray(model["scale"])
        self.coef = np.asarray(model["coef"])
        self.margin = model["margin"]
        self.frozen = model.get("frozen", False)
        assert len(self.offset) == len(self.scale) and self.coef.shape == (len(self.offset) + 1, 3)
        assert np.isfinite(self.coef).all() and (self.scale > 0).all()

    def __call__(self, vector):
        scores = np.append((vector - self.offset) / self.scale, 1) @ self.coef
        klass = int(np.argmax(scores))
        return ANGLES[klass] if scores[klass] - scores[0] >= self.margin else 0


def fit_selector(records, probe, identity):
    assert probe["passed"], "Branch phase did not pass the pre-registered gate"
    scenes = sorted({p["seed"] for p in records})
    assert len(scenes) >= 20
    Random(543).shuffle(scenes)
    val_scenes = set(scenes[:max(8, len(scenes) // 4)])
    train = [p for p in records if p["seed"] not in val_scenes]
    val = [p for p in records if p["seed"] in val_scenes]
    train_x = np.asarray([p["features"] for p in train])
    train_y = np.eye(3)[[p["label"] for p in train]]
    if len(set(np.argmax(train_y, axis=1))) < 2:
        raise ValueError("Training trajectories lack both original and corrective labels")
    offset = train_x.mean(axis=0)
    scale = train_x.std(axis=0).clip(min=1e-5)
    train_x = np.column_stack(((train_x - offset) / scale, np.ones(len(train))))
    val_x = np.asarray([p["features"] for p in val])
    val_x = np.column_stack(((val_x - offset) / scale, np.ones(len(val))))
    score = np.asarray([p["score"] for p in val])
    ref = score[:, 0]
    hypotheses = []
    for ridge in (1., 10., 100., 1000.):
        penalty = np.eye(train_x.shape[1]) * ridge
        penalty[-1, -1] = 0
        coef = np.linalg.solve(train_x.T @ train_x + penalty, train_x.T @ train_y)
        prediction = val_x @ coef
        best = prediction.argmax(axis=1)
        for margin in (0., .05, .10, .20):
            classes = np.where(prediction[np.arange(len(val)), best] - prediction[:, 0] >= margin, best, 0)
            actual = score[np.arange(len(val)), classes]
            gain = actual - ref
            unsafe = int(((ref >= .90) & (actual < .90)).sum())
            stats = {"ridge": ridge, "margin": margin, "mean_gain": float(gain.mean()),
                     "unsafe": unsafe, "corrected": int((classes != 0).sum()),
                     "beneficial": int(((gain >= .02) & (actual >= .90)).sum())}
            hypotheses.append((stats, coef))
    review = [stats for stats, _ in hypotheses]
    eligible = [(stats, coef) for stats, coef in hypotheses if stats["unsafe"] == 0
                and stats["mean_gain"] > 0 and stats["beneficial"] > 0]
    details = {"train_seeds": sorted(set(scenes) - val_scenes), "validation_seeds": sorted(val_scenes),
               "n_train": len(train), "n_validation": len(val),
               "train_label_counts": Counter(str(ANGLES[p["label"]]) for p in train),
               "val_label_counts": Counter(str(ANGLES[p["label"]]) for p in val),
               "grid": review, "passed": bool(eligible)}
    if not eligible:
        return details, None
    best, coef = max(eligible, key=lambda each: (each[0]["mean_gain"], each[0]["beneficial"], -each[0]["corrected"]))
    details["selected"] = best
    model = {"offset": offset.tolist(), "scale": scale.tolist(), "coef": coef.tolist(),
             "margin": best["margin"], "fit": details, "label_run": identity, "frozen": False}
    return details, model


def audit_episode(raw):
    seq = [x["coverage"] for x in raw["trace"]]
    assert len(seq) == 300 and all(0 <= x <= 1 for x in seq)
    episode = {"peak_coverage": max(seq), "final_coverage": seq[-1],
               "policy_queries": raw["queries"], "corrections": raw["corrections"]}
    assert episode["peak_coverage"] == raw["peak_coverage"]
    assert episode["final_coverage"] == raw["final_coverage"]
    assert raw["queries"] == sum(x["replan"] for x in raw["trace"])
    for th in (.90, .95):
        suffix = str(int(th * 100))
        value = metrics(seq, th)
        assert value == raw["hold" + suffix]
        episode.update({"hold" + suffix: value["success"], "final" + suffix: value["final"],
                        "first" + suffix: value["first_hold_step"]})
    return episode


def evaluation_summary(rows):
    arms = {arm: {} for arm in ("baseline", "direction")}
    for seed, row in rows.items():
        assert row["baseline"]["initial_state"] == row["direction"]["initial_state"]
        for arm, results in arms.items():
            results[seed] = audit_episode(row[arm])
    paired = contrast(**{ "baseline": arms["baseline"], "candidate": arms["direction"]})
    return {"n": len(rows), "arms": {arm: {metric: sum(x[metric] for x in rr.values())
            for metric in ("hold90", "final90", "hold95", "final95")} | {
                "mean_queries": mean(x["policy_queries"] for x in rr.values()),
                "corrected_scenes": sum(x["corrections"] > 0 for x in rr.values()),
                "total_corrections": sum(x["corrections"] for x in rr.values()),
            } for arm, rr in arms.items()}, "paired": paired,
            "passed": paired["final95"]["delta_rate"] > 0 and paired["final90"]["delta_rate"] >= 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SEEDS)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    identity, rows = load_split(args.directory, args.split)
    if args.split == "probe":
        summary = probe_summary(rows)
    elif args.split == "labels":
        if args.probe is None or args.head is None:
            parser.error("Fitting requires --probe and --head")
        if args.head.exists():
            parser.error("Head filename already exists")
        summary, model = fit_selector(collect_points(rows), read(args.probe), identity)
        if model is not None:
            write_json(args.head, model)
    else:
        summary = evaluation_summary(rows)
        if args.freeze and args.split != "development":
            parser.error("Only the closed-loop development split can freeze a selector")
        if args.freeze and summary["passed"]:
            if digest(args.head) != identity["selector_sha256"] or args.freeze.exists():
                raise ValueError("Expected the development selector and a new freeze filename")
            model = read(args.head)
            model.update(frozen=True, development=summary, development_run=identity)
            write_json(args.freeze, model)
    write_json(args.summary, summary)
    import json
    print(json.dumps({k: v for k, v in summary.items() if k not in {"points", "grid", "paired"}},
                     indent=2, default=dict))


if __name__ == "__main__":
    main()
