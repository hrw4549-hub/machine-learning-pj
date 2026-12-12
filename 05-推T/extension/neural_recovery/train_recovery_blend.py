"""Learn which recovery blend will improve terminal success on the current scene."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from collect_recovery_blend import COUNT, START
from evaluate import STEPS
from evaluate_clean_stability import digest
from evaluate_ensemble_stability import CHECKPOINTS
from recovery_blend import DECISION_STEP, FEATURES, PROFILES, WEIGHTS, choose, head

SEED = 51129


def samples(runs, device, excluded=None):
    opener = digest(runs / "directional/step_007000.pt")
    if excluded is None:
        try:
            from train_unified import known_tests

            excluded = known_tests(runs)
        except ImportError:
            excluded = set()
            results_dir = Path(__file__).resolve().parent / "results"
            if results_dir.is_dir():
                for res_path in sorted(results_dir.glob("*.json")):
                    payload = json.loads(res_path.read_text(encoding="utf-8"))
                    if isinstance(payload, dict):
                        for key in ("episodes",):
                            for ep in payload.get(key, []) if isinstance(payload.get(key), list) else []:
                                if isinstance(ep, dict) and "seed" in ep:
                                    excluded.add(int(ep["seed"]))
                        for sect in payload.values():
                            if isinstance(sect, dict):
                                for ep in sect.get("episodes", []) if isinstance(sect.get("episodes"), list) else []:
                                    if isinstance(ep, dict) and "seed" in ep:
                                        excluded.add(int(ep["seed"]))
                                if isinstance(sect.get("traces"), dict):
                                    excluded.update(int(k) for k in sect["traces"].keys() if str(k).isdigit())
            if not excluded:
                print("Warning: train_unified is not bundled and --excluded-seeds was not provided; continuing without additional test-seed exclusion.")
    groups = {"train": [], "validation": []}
    seeds = {name: [] for name in ("train", "validation", "unsafe", "no_decision")}
    for boundary, begin in START.items():
        for index in range(COUNT):
            seed = begin + index
            path = runs / "blend/data" / f"{seed}.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            if (seed in excluded or row["seed"] != seed or row["boundary"] != boundary
                    or row["models"] != CHECKPOINTS or row["opener"] != opener):
                raise ValueError(f"Incorrect sample source: {path}")
            data = row["sample"]
            if data is None:
                seeds["no_decision" if row["legal"] else "unsafe"].append(seed)
                continue
            x = np.asarray(data["features"], dtype=np.float32)
            traces = np.asarray(data["coverage"], dtype=np.float64)
            if (not row["legal"] or x.shape != (FEATURES,) or not np.isfinite(x).all()
                    or traces.shape != (len(WEIGHTS), STEPS - boundary - DECISION_STEP)
                    or not ((traces >= 0) & (traces <= 1)).all()):
                raise ValueError(f"Malformed recovery trajectories: {path}")
            floor = traces[:, -10:].min(1)
            targets = np.stack((floor >= .90, floor >= .95, floor), axis=-1)
            group = "validation" if index % 4 == 0 else "train"
            groups[group].append((x, targets, boundary))
            seeds[group].append(seed)
    tensors = {}
    for name, rows in groups.items():
        x, y, boundaries = zip(*rows)
        weights = [1. / boundaries.count(b) for b in boundaries]
        tensors[name] = tuple(torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
                              for a in (x, y, weights))
    return tensors, seeds, opener


def loss(raw, y):
    classification = F.binary_cross_entropy_with_logits(raw[..., :2], y[..., :2], reduction="none").mean((1, 2))
    predictions = raw.sigmoid()
    coverage = F.smooth_l1_loss(predictions[..., 2], y[..., 2], beta=.1, reduction="none").mean(1)
    weights = y.new_tensor([.35, .45, .20])
    utility, target = predictions @ weights, y @ weights
    differences = utility[:, 1:] - utility[:, :1]
    true_differences = target[:, 1:] - target[:, :1]
    paired = F.smooth_l1_loss(differences, true_differences, beta=.12, reduction="none").mean(1)
    return classification + coverage + paired


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    out = args.output or args.runs / "blend"
    excluded = None
    if args.excluded_seeds:
        excluded = set(json.loads(args.excluded_seeds.read_text(encoding="utf-8")))
    data, seeds, opener = samples(args.runs, torch.device(args.device), excluded)
    out.mkdir(parents=True, exist_ok=True)
    x, y, weights = data["train"]
    vx, vy, vw = data["validation"]
    net = head().to(x.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.04)
    best, history = float("inf"), []
    for step in range(1, 451):
        net.train()
        index = torch.multinomial(weights, 48, replacement=True)
        values = net(x[index]).reshape(-1, len(WEIGHTS), 3)
        batch = loss(values, y[index]).mean()
        optimizer.zero_grad(set_to_none=True)
        batch.backward()
        optimizer.step()
        if step % 10 == 0:
            net.eval()
            with torch.no_grad():
                errors = loss(net(vx).reshape(-1, len(WEIGHTS), 3), vy)
                val = float((vw * errors).sum() / vw.sum())
            history.append({"step": step, "train_loss": float(batch.detach()), "validation_loss": val})
            if val < best:
                best = val
                best_step = step
                best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    report = {}
    with torch.no_grad():
        values = net(vx).reshape(-1, len(WEIGHTS), 3)
        for name, margin in PROFILES.items():
            decisions = choose(values, margin)
            selected = vy[torch.arange(len(vx), device=vx.device), decisions]
            gains = selected - vy[:, 0]
            report[name] = {"switches": int((decisions != 0).sum()),
                            "add90_95": (gains[:, :2] > 0).sum(0).tolist(),
                            "lost90_95": (gains[:, :2] < 0).sum(0).tolist()}
        oracle = (vy[:, :, :2].max(1).values > vy[:, 0, :2]).sum(0).tolist()
    record = {"seed": SEED, "device": args.device, "best_step": best_step, "opener": opener,
              "seeds": seeds, "checksums": CHECKPOINTS, "offline": report,
              "oracle_add90_95": oracle, "history": history}
    (out / "training.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    torch.save({"model": best_state, "models_sha256": CHECKPOINTS, "step": best_step}, out / "head.pt")
    print(json.dumps({"best_step": best_step, "counts": {k: len(v) for k, v in seeds.items()},
                      "offline": report, "oracle": oracle}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument('--output', type=Path)
    parser.add_argument('--excluded-seeds', type=Path)
    train(parser.parse_args())

