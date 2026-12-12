"""Train and evaluate a small recovery selector using paired simulation outcomes."""

import argparse
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from collect_recovery_options import NAMES, TRAIN_START, make_options, router_features
from compare_recovery import compare_settings, summarize, trace_rows
from evaluate import GROUPS, STEPS, fixed_scenes, run_episode, summarize as episode_summary

MARGINS = (0., .08)
TRAINING_SEEDS = (46507, 46517, 46527, 46537, 46547)


def excluded_seeds(runs):
    with np.load(runs / "data/windows.npz") as dataset:
        used = set(dataset["seed"].tolist())
    earlier = json.loads((runs / "classic/split_audit.json").read_text(encoding="utf-8"))
    for split in earlier["closed_loop_seeds"].values():
        for seeds in split.values():
            used.update(seeds)
    args = SimpleNamespace(archives=runs.parent, split="recovery_test")
    for group in GROUPS:
        used.update(seed for seed, _ in fixed_scenes(args, group))
    return used


def training_data(runs, count):
    directory = runs / "router/rollouts"
    used = excluded_seeds(runs)
    rows = []
    seen = set()
    provenance = set()
    for boundary, start in TRAIN_START.items():
        for seed in range(start, start + count):
            file = directory / f"{boundary}-{seed}.json"
            row = json.loads(file.read_text(encoding="utf-8"))
            if row["seed"] != seed or row["boundary"] != boundary or seed in used or seed in seen:
                raise ValueError(f"Conflicting data at {file}.")
            seen.add(seed)
            provenance.add(json.dumps({k: row[k] for k in ("models", "opener")}, sort_keys=True))
            if "outcomes" in row:
                rows.append(row)
    if len(provenance) != 1:
        raise ValueError("The data used different policy checkpoints.")
    features = np.asarray([row["features"] for row in rows], dtype=np.float32)
    floor = np.asarray([[row["outcomes"][name]["floor"] for name in NAMES] for row in rows], dtype=np.float32)
    if not np.isfinite(features).all() or not ((floor >= 0.) & (floor <= 1.)).all():
        raise ValueError("Invalid closure records.")
    by_budget = {}
    for boundary in TRAIN_START:
        indices = [i for i, row in enumerate(rows) if row["boundary"] == boundary]
        f = floor[indices]
        by_budget[str(STEPS - boundary)] = {
            "eligible": len(f), "rejected": count - len(f),
            "final90": (f >= .90).sum(axis=0).tolist(),
            "final95": (f >= .95).sum(axis=0).tolist(),
            "any_final90": int((f.max(axis=1) >= .90).sum()),
            "any_final95": int((f.max(axis=1) >= .95).sum()),
        }
    labels = np.stack((floor >= .90, floor >= .95, floor), axis=-1).astype(np.float32)
    metadata = {"options": list(NAMES), "training_seeds": sorted(seen), "by_budget": by_budget,
                **json.loads(next(iter(provenance)))}
    return torch.from_numpy(features), torch.from_numpy(labels), metadata


def network():
    return nn.Sequential(nn.Linear(11, 32), nn.SiLU(), nn.Dropout(.15),
                         nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, len(NAMES) * 3))


def train(runs, count, device):
    x, y, meta = training_data(runs, count)
    center, scale = x.mean(0), x.std(0).clamp_min(.05)
    x, y = ((x - center) / scale).to(device), y.to(device)
    weights, logs = [], []
    for seed in TRAINING_SEEDS:
        torch.manual_seed(seed)
        model = network().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.05)
        losses = []
        for step in range(240):
            i = torch.randint(len(x), (48,), device=device)
            output = model(x[i]).reshape(-1, len(NAMES), 3)
            loss = F.binary_cross_entropy_with_logits(output[..., :2], y[i, ..., :2])
            loss += F.smooth_l1_loss(output[..., 2].sigmoid(), y[i, ..., 2], beta=.10)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (step + 1) % 60 == 0:
                losses.append({"step": step + 1, "batch_loss": float(loss.detach())})
        logs.append({"seed": seed, "loss_samples": losses})
        weights.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
    meta["training"] = {"device": device, "steps": 240, "batch": 48, "learning_rate": .002,
                        "weight_decay": .05, "dropout": .15, "members": logs}
    directory = runs / "router"
    torch.save({"center": center, "scale": scale, "weights": weights, "meta": meta},
               directory / "selector.pt")
    (directory / "training.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta["by_budget"], indent=2), flush=True)


class Selector:
    def __init__(self, options, payload, budget, margin):
        self.options = options
        self.center = payload["center"]
        self.scale = payload["scale"]
        self.budget = budget
        self.margin = margin
        self.networks = [network().eval() for _ in payload["weights"]]
        for model, weights in zip(self.networks, payload["weights"]):
            model.load_state_dict(weights)

    def reset(self, seed):
        self.seed = seed
        self.choice = None

    @property
    def stopped_target(self):
        return None if self.choice is None else self.options[self.choice].stopped_target

    @torch.inference_mode()
    def action(self, env, pose):
        if self.choice is None:
            x = (torch.from_numpy(router_features(pose, self.budget)) - self.center) / self.scale
            predicted = torch.stack([net(x).reshape(len(NAMES), 3).sigmoid()
                                     for net in self.networks]).mean(dim=0)
            utility = predicted @ torch.tensor([.45, .45, .10])
            chosen = int(utility.argmax())
            self.choice = chosen if utility[chosen] - utility[0] > self.margin else 0
            self.options[self.choice].reset(self.seed)
        return self.options[self.choice].action(env, pose)


def evaluate(args):
    sys.path.insert(0, str(args.simulator_package.resolve() / "code"))
    from run_precision import make_simulators
    from simulation_state import ResetBlock

    runs = args.runs
    checkpoint = runs / "router/selector.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    options, digests = make_options(runs)
    if payload["meta"]["models"] != digests or payload["meta"]["options"] != list(NAMES):
        raise ValueError("Selector and recovery weights do not match.")
    if args.mode == "dev":
        split = "validation"
        name = f"dev_{args.margin:.2f}"
        margin = args.margin
    else:
        split = "router_test"
        name = "test_candidate"
        selection = json.loads((runs / "router/selection.json").read_text(encoding="utf-8"))
        margin = selection["margin"]
        if selection["checkpoint"] != sha256(checkpoint.read_bytes()).hexdigest():
            raise ValueError("The selector changed after development.")
    out = runs / "router" / name
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"-{args.shard}" if args.shards > 1 else ""
    group = args.group
    scenes = fixed_scenes(SimpleNamespace(split=split, archives=runs.parent), group)[args.shard::args.shards]
    budget = STEPS - int(group.removeprefix("reset")) if group != "clean" else STEPS
    router = Selector(options, payload, budget, margin) if group != "clean" else None
    env, fork, rp = make_simulators()
    rows, traces = [], {}
    choices = Counter()
    try:
        for seed, archive in scenes:
            row, trace = run_episode(env, rp, ResetBlock, options[0], seed, archive, router)
            row["option"] = NAMES[router.choice] if router is not None else NAMES[0]
            choices[row["option"]] += 1
            rows.append(row)
            traces[str(seed)] = trace
    finally:
        env.close()
        fork.close()
    record = {"group": group, "split": split, "execute": 2, "candidates": 0, "refine": False,
              "checkpoint_sha256": digests["mlp_mixture/step_012000.pt"],
              "second_sha256": digests["gru_mixture/step_012000.pt"], "stop_sha256": digests["stop/stop.pt"],
              "recovery": {"trigger": "known_reset_event", "selector_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
                           "utility_margin": margin},
              "summary": episode_summary(rows), "episodes": rows, "traces": traces}
    path = out / f"{group}{suffix}.json.gz"
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as stream:
        json.dump(record, stream, allow_nan=False)
    temp.replace(path)
    print(group, json.dumps(record["summary"]), dict(choices), flush=True)


def select(runs):
    directory = runs / "router"
    groups = GROUPS[1:]
    baseline = summarize(runs, runs / "dev_ensemble_hold", "validation", groups)
    trials, ordering = {}, {}
    for margin in MARGINS:
        model = summarize(runs, directory / f"dev_{margin:.2f}", "validation", groups)
        compare_settings(baseline, model)
        changes = [{m: model["groups"][g][m] - baseline["groups"][g][m] for m in ("final90", "final95")}
                   for g in groups]
        guard = min(v for group in changes for v in group.values()) >= 0
        gain95 = sum(group["final95"] for group in changes)
        gain90 = sum(group["final90"] for group in changes)
        ordering[margin] = (guard and (gain95 > 0 or gain90 > 0), gain95, gain90)
        trials[str(margin)] = model
    choice = max(MARGINS, key=ordering.__getitem__)
    result = {"margin": choice, "passes_dev": bool(ordering[choice][0]), "baseline": baseline,
              "trials": trials, "checkpoint": sha256((directory / "selector.pt").read_bytes()).hexdigest()}
    with (directory / "selection.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(choice, result["passes_dev"], ordering)


def compare(runs):
    directory = runs / "router"
    baseline_path, candidate_path = directory / "test_baseline", directory / "test_candidate"
    baseline = summarize(runs, baseline_path, "router_test")
    candidate = summarize(runs, candidate_path, "router_test")
    compare_settings(baseline, candidate)
    selected = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    recovery = candidate["recovery"]
    if recovery["selector_sha256"] != selected["checkpoint"] or recovery["utility_margin"] != selected["margin"]:
        raise ValueError("Test policy differs from the frozen selection.")
    trained = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    excluded = excluded_seeds(runs) | set(trained["training_seeds"])
    paired, seen = {}, set()
    for group in GROUPS:
        before, after = trace_rows(baseline_path, group), trace_rows(candidate_path, group)
        if len(before) != 50 or before.keys() != after.keys() or (excluded | seen).intersection(before):
            raise ValueError(f"Non-independent or incomplete test scenes in {group}.")
        seen.update(before)
        if group == "clean" and any(before[s][1] != after[s][1] for s in before):
            raise ValueError("Unperturbed behavior changed.")
        paired[group] = {
            "options": dict(Counter(v[0]["option"] for v in after.values())),
            "seeds": sorted(before),
            **{m: {"gains": sum(not before[s][0][m] and after[s][0][m] for s in before),
                   "losses": sum(before[s][0][m] and not after[s][0][m] for s in before)}
               for m in ("final90", "final95")},
        }
    result = {"baseline": baseline, "candidate": candidate, "paired": paired, "selection": selected["margin"]}
    (directory / "paired_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for group in GROUPS:
        print(group, baseline["groups"][group], candidate["groups"][group], paired[group]["options"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "dev", "select", "test", "compare"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--simulator-package", type=Path)
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--margin", type=float, choices=MARGINS)
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "train":
        train(args.runs, args.count, args.device)
    elif args.mode == "select":
        select(args.runs)
    elif args.mode == "compare":
        compare(args.runs)
    else:
        if args.simulator_package is None or args.group is None or not 0 <= args.shard < args.shards:
            parser.error("Evaluation requires a simulator, a group and a valid shard index.")
        if args.mode == "dev" and args.margin is None:
            parser.error("Development runs require a margin.")
        evaluate(args)
