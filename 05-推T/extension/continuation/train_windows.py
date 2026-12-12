"""Compare short- and long-window labels on the same screened Panda paths."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import groupby
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cleaning"))
from train_rankers import FEATURES, SEED, UPDATES, predict, train, digest, write_json
from summarize import read_json

ARMS = ("short", "long")


def read_labels(probes, old_labels):
    extensions = {}
    manifests = sorted(probes.glob("shard*/run.json"))
    if len(manifests) != 8:
        raise ValueError("Missing probe manifests")
    seeds = set()
    for path in manifests:
        manifest = read_json(path)
        for seed in manifest["seeds"]:
            if seed in seeds:
                raise ValueError(f"Duplicate scene {seed}")
            seeds.add(seed)
            record = read_json(path.parent / f"{seed}.json.gz")
            if record["seed"] != seed:
                raise ValueError(f"Scene mismatch for {seed}")
            for case in record["cases"]:
                for index, result in enumerate(case["branches"]):
                    key = (seed, case["step"], index)
                    assert key not in extensions
                    assert len(result["continuation"]) == 32
                    assert result["long_min10"] == min(step["coverage"] for step in result["continuation"][-10:])
                    extensions[key] = {k: v for k, v in result.items() if k != "continuation"}
                    extensions[key]["reference_long"] = case["ref_long_min10"]
                    extensions[key]["reference_short"] = case["ref_short_min10"]
    labels = read_json(old_labels)
    if seeds != set(range(756000, 756056)) or len(extensions) != len(labels) or len(labels) != 264:
        raise ValueError("Probe inventory differs from original data")
    for row in labels:
        additional = extensions.pop((row["seed"], row["step"], row["branch"]))
        assert additional["short"] == row["usable"] and additional["short_min10"] == row["end_min10"]
        row.update(additional)
    assert not extensions
    return sorted(labels, key=lambda r: (r["seed"], r["step"], r["branch"]))


def counts(labels):
    switch = Counter(f'{int(r["short"])}->{int(r["long"])}' for r in labels)
    return {"n": len(labels), "transitions": dict(switch),
            "short_positive_with_long_below95": sum(r["short"] and r["long_min10"] < .95 for r in labels),
            "short_positive_with_long_below90": sum(r["short"] and r["long_min10"] < .90 for r in labels),
            "short_positive_still95_but_insufficient_gain": sum(
                r["short"] and not r["long"] and r["long_min10"] >= .95 for r in labels),
            "new_positive_from_quarantine": sum(r["long"] and bool(r["quarantine_reason"]) for r in labels)}


def fit(rows, arm):
    # Both arms share the same 216 rows and the same full-fold normalization.
    return train([{**row, "usable": row[arm]} for row in rows], "clean")


def loo(rows):
    result = []
    for withheld in sorted({r["seed"] for r in rows}):
        fit_rows = [r for r in rows if r["seed"] != withheld]
        valid = [r for r in rows if r["seed"] == withheld]
        scores = {}
        for arm in ARMS:
            model, center, scale, _ = fit(fit_rows, arm)
            scores[arm] = predict(model, center, scale, [r["features"] for r in valid])
        for step, indices in groupby(range(len(valid)), key=lambda i: valid[i]["step"]):
            indices = list(indices)
            result.append({"seed": withheld, "step": step, "geometry": valid[indices[0]],
                           **{arm: valid[max(indices, key=lambda i: scores[arm][i])] for arm in ARMS}})
    table = {}
    for name in ("geometry", *ARMS):
        selected = [row[name] for row in result]
        table[name] = {"n": len(selected), "strict_long": sum(r["long"] for r in selected),
                       "long95": sum(r["long_min10"] >= .95 for r in selected),
                       "long_below90": sum(r["long_min10"] < .90 for r in selected),
                       "strict_short": sum(r["short"] for r in selected)}
    return {"scores": table, "cases": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--old-labels", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    rows = read_labels(args.probe, args.old_labels)
    retained = [r for r in rows if r["quarantine_reason"] is None]
    assert len(retained) == 216
    report = {"all": counts(rows), "retained": counts(retained)}
    manifest = {"labels": report, "source_labels_sha256": digest(args.old_labels),
                "replay_sha256": {str(p.relative_to(args.probe)): digest(p)
                                  for p in sorted(args.probe.glob("shard*/*")) if p.is_file()},
                "trainer_sha256": digest(Path(train.__code__.co_filename)), "source_sha256": digest(Path(__file__)),
                "seed": SEED, "updates": UPDATES, "torch": str(torch.__version__),
                "gpu": torch.cuda.get_device_name(), "optimizer": {"lr": .003, "weight_decay": .01},
                "positive_weight": 2.0, "features": list(FEATURES)}
    write_json(root / "training.json", manifest)
    write_json(root / "labels.json", rows)
    results = loo(rows)
    write_json(root / "scene_loo.json", results)
    hashes = {}
    for arm in ARMS:
        model, center, scale, log = fit(rows, arm)
        path = root / f"{arm}.pt"
        temp = path.with_suffix(".tmp")
        torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "center": center.cpu(),
                    "scale": scale.cpu(), "features": list(FEATURES), "arm": arm,
                    "training_sha256": digest(root / "training.json")}, temp)
        temp.replace(path)
        hashes[arm] = digest(path)
        write_json(root / f"{arm}_loss.json", log)
    write_json(root / "weights.json", hashes)
    print(report, results["scores"])


if __name__ == "__main__":
    main()

