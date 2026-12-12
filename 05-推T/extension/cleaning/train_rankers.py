"""Train matched CUDA contact rankers on peak labels and screened labels."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "contact"))
from fit_contact_selector import FEATURES, features
from summarize_probe import load_results, digest, write_json

ARMS = ("raw", "clean")
SEED = 1947
UPDATES = 250


def architecture():
    return torch.nn.Sequential(torch.nn.Linear(len(FEATURES), 32), torch.nn.GELU(),
                               torch.nn.Linear(32, 32), torch.nn.GELU(), torch.nn.Linear(32, 1))


def datapoints(rp, rows):
    result = []
    for seed, row in sorted(rows.items()):
        for case in row["cases"]:
            for index, branch in enumerate(case["pushes"]):
                trace = branch["trace"]
                peak = max(row["coverage"] for row in trace)
                end = min(row["coverage"] for row in trace[-10:])
                contact = sum(row["contact_samples"] for row in trace if row["phase"] == "push")
                passed = (end >= .95 and end - case["reference_end_min10"] >= .01
                          and end - case["initial_coverage"] >= .005 and contact > 0)
                assert passed == branch["usable"] and peak == branch["peak"] and end == branch["end_min10"]
                weak = peak >= .95
                reason = None if not weak or passed else ("transient95" if end < .95 else "insufficient_correction")
                result.append({"seed": seed, "step": case["step"], "branch": index, "peak95": weak,
                               "usable": passed, "end_min10": end, "quarantine_reason": reason,
                               "features": features(rp, branch["plan"], case["initial_coverage"])})
    return result


def train(rows, arm):
    torch.manual_seed(SEED)
    device = torch.device("cuda")
    inputs = torch.tensor([r["features"] for r in rows], device=device, dtype=torch.float32)
    center = inputs.mean(dim=0)
    scale = inputs.std(dim=0, unbiased=False).clamp(min=1e-8)
    # Normalize with the shared fold features, then screen only the training labels.
    keep = [i for i, row in enumerate(rows) if arm == "raw" or row["quarantine_reason"] is None]
    assert keep and any(rows[i]["usable"] for i in keep)
    data = ((inputs - center) / scale)[keep]
    target = torch.tensor([rows[i]["peak95" if arm == "raw" else "usable"] for i in keep],
                          dtype=torch.float32, device=device).reshape(-1, 1)
    model = architecture().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    loss_func = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2., device=device))
    log = []
    for update in range(1, UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_func(model(data), target)
        loss.backward()
        optimizer.step()
        if update == 1 or update % 10 == 0:
            log.append({"update": update, "bce": loss.item()})
    if not torch.isfinite(loss):
        raise ValueError("Non-finite loss")
    return model.eval(), center, scale, log


@torch.inference_mode()
def predict(model, center, scale, values):
    data = torch.tensor(values, dtype=torch.float32, device=center.device)
    return model((data - center) / scale).flatten().cpu().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    from src.panda_env import rp

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    rows = datapoints(rp, load_results(args.probes))
    manifest = {
        "source_sha256": {str(path.relative_to(args.probes)): digest(path)
                          for path in sorted(args.probes.glob("shard*/*")) if path.is_file()},
        "feature_source_sha256": digest(Path(features.__code__.co_filename)),
        "code_sha256": digest(Path(__file__)), "seed": SEED, "updates": UPDATES,
        "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
        "optimizer": {"type": "AdamW", "lr": .003, "weight_decay": .01}, "pos_weight": 2.,
        "examples": len(rows), "weak_positives": sum(r["peak95"] for r in rows),
        "strict_positives": sum(r["usable"] for r in rows),
        "quarantine": dict(Counter(r["quarantine_reason"] for r in rows if r["quarantine_reason"])),
    }
    write_json(root / "training.json", manifest)
    write_json(root / "labels.json", rows)
    validation = []
    for seed in sorted({r["seed"] for r in rows}):
        fit = [r for r in rows if r["seed"] != seed]
        valid = [r for r in rows if r["seed"] == seed]
        scores = {}
        for arm in ARMS:
            model, center, scale, _ = train(fit, arm)
            scores[arm] = predict(model, center, scale, [r["features"] for r in valid])
        for step in sorted({r["step"] for r in valid}):
            idx = [i for i, r in enumerate(valid) if r["step"] == step]
            winners = {arm: valid[max(idx, key=lambda i: scores[arm][i])] for arm in ARMS}
            validation.append({"seed": seed, "step": step, "geometry": valid[idx[0]], **winners})
    summary = {}
    for method in ("geometry", *ARMS):
        chosen = [row[method] for row in validation]
        summary[method] = {"n": len(chosen), "strict": sum(r["usable"] for r in chosen),
                           "final95": sum(r["end_min10"] >= .95 for r in chosen),
                           "below90": sum(r["end_min10"] < .90 for r in chosen),
                           "mean_min10": float(np.mean([r["end_min10"] for r in chosen]))}
    write_json(root / "scene_loo.json", {"scores": summary, "rows": validation})
    files = {}
    for arm in ARMS:
        model, center, scale, log = train(rows, arm)
        path = root / f"{arm}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "center": center.cpu(),
                    "scale": scale.cpu(), "features": list(FEATURES), "arm": arm,
                    "training_sha256": digest(root / "training.json")}, temporary)
        temporary.replace(path)
        files[arm] = digest(path)
        write_json(root / f"{arm}_loss.json", log)
    write_json(root / "weights.json", files)
    print(manifest["quarantine"], summary)


if __name__ == "__main__":
    main()

