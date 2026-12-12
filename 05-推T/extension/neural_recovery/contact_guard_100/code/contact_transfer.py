"""Collect, train and test a neural scorer for alternative Push-T contacts."""

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from collect_recovery_blend import observe
from contact_recovery import ContactRecovery, DECISION_AGE, FEATURES, MODES
from evaluate import Policy, STEPS
from evaluate_clean_stability import digest
from mixture import rotate
from precision_transfer import OPENER, make_blend, provenance
from summarize_clean_stability import paired_success
from train_unified import known_tests

PROTOCOL = {
    "train": {150: (931000, 96), 210: (932000, 96)},
    "dev": {150: (933000, 48), 210: (934000, 48)},
    "test": {150: (935000, 48), 210: (936000, 48)},
}
MARGINS = (.04, .08, .14)
FIELDS = ("process90", "process95", "final90", "final95")
MODEL_SEED = 19853


class ContactValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURES, 64), nn.LayerNorm(64), nn.SiLU(),
                                 nn.Dropout(.12), nn.Linear(64, 40), nn.SiLU(), nn.Linear(40, 3))

    def forward(self, vectors):
        return self.net(vectors)


def root(args):
    return args.runs / "contact_transfer"


def identity(runs):
    return {**provenance(runs), "control": digest(Path(__file__).with_name("contact_recovery.py")),
            "experiment": digest(Path(__file__))}


def opening_pose(env, opener, rp, seed, boundary):
    from contact_path import clearance, BOXES
    from disturbance_portfolio import intervention

    env.reset_scene(rp.scene_for(seed))
    xyz, matrix = (item.copy() for item in env.block_pose())
    angle = observe(env)[4]
    contacts = env.contact_substep_samples
    opener.reset(seed)
    first, stage, targets = None, None, []
    for tick in range(boundary):
        pose = observe(env)
        if first is None:
            local_tip = rotate(pose[:2] - xyz[:2], -angle)
            if (clearance(local_tip, BOXES * rp.SCALE) >= .024
                    and np.linalg.norm(pose[2:4] - xyz[:2]) < .001):
                stage = (tick, local_tip)
        command = env.execute_xy(opener.action(env, pose))
        targets.append(rotate(command - xyz[:2], -angle))
        if first is None and env.contact_substep_samples > contacts:
            first = tick
    event = intervention(env, rp, xyz, matrix, range(boundary))
    if event is None:
        return False, None
    event.apply(env, {"block_xyz": env.block_pose()[0].tolist(), "coverage": float(env.coverage())})
    opening = None
    if first is not None and stage is not None and first - stage[0] <= 12:
        opening = {"staging": stage[1], "push": np.asarray(targets[stage[0]:min(first + 6, boundary)])}
    return True, opening


def rollout(env, policy, steps):
    result = []
    for _ in range(steps):
        env.execute_xy(policy.action(env, observe(env)))
        result.append(float(env.coverage()))
    return result


def estimate(model, features, margin):
    values = model(torch.from_numpy(features)).sigmoid()
    scores = values @ values.new_tensor([.43, .42, .15])
    best = int(scores.argmax())
    if (scores[best] - scores[0] <= margin or values[0, 1] >= .65
            or values[best, 0] + .05 < values[0, 0]):
        return 0
    return best


@torch.inference_mode()
def trial(env, fork, copier, opener, blend, rp, seed, boundary, model, margin):
    valid, opening = opening_pose(env, opener, rp, seed, boundary)
    if not valid:
        return None
    policy = ContactRecovery(blend, rp, opening)
    policy.reset(seed)
    prefix = rollout(env, policy, DECISION_AGE)
    features, routes = policy.prepare(observe(env))
    if features.shape != (1 + len(routes), FEATURES):
        raise ValueError(f"Unexpected feature shape {features.shape}")
    remaining = STEPS - boundary - len(prefix)
    modes = [0, *(route.mode for route in routes)]
    traces = {}
    index = None
    selected = range(1, len(modes))
    if model is not None:
        index = estimate(model, features, margin)
        selected = [index] if index else []
    for k in selected:
        copier.sync_fork(env)
        alternative = deepcopy(policy, {id(rp): rp})
        alternative.select(routes[k - 1])
        old_contacts = fork.contact_substep_samples
        traces[str(modes[k])] = {"coverage": prefix + rollout(fork, alternative, remaining)}
        traces[str(modes[k])]["contacts"] = fork.contact_substep_samples - old_contacts
    if model is None and routes:
        copier.sync_fork(env)
        clone_trace = rollout(fork, deepcopy(policy, {id(rp): rp}), remaining)
    old_contacts = env.contact_substep_samples
    baseline = rollout(env, policy, remaining)
    if model is None and routes:
        np.testing.assert_array_equal(baseline, clone_trace)
    traces["0"] = {"coverage": prefix + baseline, "contacts": env.contact_substep_samples - old_contacts}
    return {"features": features.tolist(), "modes": modes, "traces": traces,
            "selected": modes[index] if index is not None else None}


def collect(args):
    sys.path.insert(0, str(args.simulator.resolve() / "code"))
    from protocol import write_json
    from run_precision import make_simulators
    from simulation_state import LocalPreview

    output = root(args) / args.split
    output.mkdir(parents=True, exist_ok=True)
    hashes = identity(args.runs)
    seed0, count = PROTOCOL[args.split][args.boundary]
    budget = STEPS - args.boundary
    model, margin, checksum = None, None, None
    if args.split == "test":
        choice = read(root(args) / "selection.json")
        checkpoint = root(args) / "head.pt"
        checksum = digest(checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload["hashes"] != hashes or choice["checkpoint"] != checksum:
            raise ValueError("The frozen model or code changed.")
        model = ContactValue().eval()
        model.load_state_dict(payload["model"])
        margin = choice["margin"]
    env, fork, rp = make_simulators()
    copier = LocalPreview(fork)
    opener = Policy(args.runs / OPENER, 2)
    blend = make_blend(args.runs, budget)
    try:
        for i in range(args.shard, count, args.shards):
            seed = seed0 + i
            target = output / f"{seed}.json"
            if target.exists():
                continue
            result = trial(env, fork, copier, opener, blend, rp, seed, args.boundary, model, margin)
            write_json(target, {"seed": seed, "split": args.split, "boundary": args.boundary,
                                "hashes": hashes, "checkpoint": checksum, "trial": result})
            print(seed, "unsafe" if result is None else f"routes={result['modes']} pick={result['selected']}", flush=True)
    finally:
        env.close()
        fork.close()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(args, split):
    hashes = identity(args.runs)
    parent = root(args)
    checksum = digest(parent / "head.pt") if split == "test" else None
    excluded = known_tests(args.runs)
    cohorts, audit = {}, Counter()
    for boundary, (start, count) in PROTOCOL[split].items():
        data = []
        for seed in range(start, start + count):
            candidate = read(parent / split / f"{seed}.json")
            if (seed in excluded or candidate["seed"] != seed or candidate["split"] != split
                    or candidate["boundary"] != boundary or candidate["hashes"] != hashes
                    or candidate["checkpoint"] != checksum):
                raise ValueError(f"Unexpected source for {split} scene {seed}")
            row = candidate["trial"]
            if row is None:
                audit[f"{boundary}/unsafe"] += 1
                continue
            modes = row["modes"]
            chosen = row["selected"]
            features = np.asarray(row["features"], dtype=np.float32)
            expected = set(modes) if split != "test" else {0, chosen}
            if (not modes or modes[0] != 0 or modes != sorted(set(modes))
                    or not set(modes) <= set(range(len(MODES))) or features.shape != (len(modes), FEATURES)
                    or not np.isfinite(features).all() or set(map(int, row["traces"])) != expected
                    or (split == "test" and chosen not in modes)):
                raise ValueError(f"Invalid contact alternatives for {seed}")
            for entry in row["traces"].values():
                cover = np.asarray(entry["coverage"])
                baseline = row["traces"]["0"]["coverage"]
                if (cover.shape != (STEPS - boundary,) or not ((cover >= 0) & (cover <= 1)).all()
                        or cover[:DECISION_AGE].tolist() != baseline[:DECISION_AGE]
                        or entry["contacts"] < 0):
                    raise ValueError(f"Contaminated counterfactual trace for {seed}")
            data.append((seed, row, features))
            audit[f"{boundary}/valid"] += 1
            for mode in modes[1:]:
                audit[f"{boundary}/{MODES[mode]}"] += 1
        cohorts[boundary] = data
    return cohorts, dict(audit)


def metrics(entry):
    coverage = np.asarray(entry["coverage"])
    floors = np.lib.stride_tricks.sliding_window_view(coverage, 10).min(1)
    return {**{f"process{p}": bool((floors >= p / 100).any()) for p in (90, 95)},
            **{f"final{p}": bool(floors[-1] >= p / 100) for p in (90, 95)},
            "last": float(coverage[-1]), "floor": float(floors[-1]), "peak": float(coverage.max()),
            "contact_after_decision": entry["contacts"] > 0}


def targets(row):
    values = [metrics(row["traces"][str(mode)]) for mode in row["modes"]]
    return np.asarray([[v["final90"], v["final95"], v["floor"]] for v in values], dtype=np.float32)


def potentials(rows):
    answer = {}
    for budget, cohort in rows.items():
        opportunities = [targets(row) for _, row, _ in cohort]
        answer[budget] = {"n": len(cohort), "eligible": sum(len(x) > 1 for x in opportunities),
                          "base": np.stack([x[0, :2] for x in opportunities]).sum(0).astype(int).tolist(),
                          "best": np.stack([x[:, :2].max(0) for x in opportunities]).sum(0).astype(int).tolist(),
                          "best_modes": dict(Counter(MODES[row["modes"][int((x @ np.array([.43, .42, .15])).argmax())]]
                                                     for (_, row, _), x in zip(cohort, opportunities)))}
    return answer


def objective(network, x, y, mask):
    scores = network(x)
    p = scores.sigmoid()
    weights = x.new_tensor([.43, .42, .15])
    pred, truth = p @ weights, y @ weights
    delta = nn.functional.smooth_l1_loss(
        (pred - pred[:, :1])[mask], (truth - truth[:, :1])[mask], beta=.08)
    return (nn.functional.binary_cross_entropy_with_logits(scores[mask][:, :2],
                                                           y[mask][:, :2])
            + .5 * nn.functional.smooth_l1_loss(p[mask][:, 2], y[mask][:, 2], beta=.08) + 1.5 * delta)


def batches(rows, device):
    def stack(rows, width, dtype):
        result = np.zeros((len(rows), len(MODES), width), dtype=dtype)
        for i, row in enumerate(rows):
            result[i, :len(row)] = row
        return torch.as_tensor(result, device=device)

    x, y = zip(*rows)
    valid = [np.ones((len(v), 1), dtype=bool) for v in x]
    return stack(x, FEATURES, np.float32), stack(y, 3, np.float32), stack(valid, 1, bool).squeeze(-1)


def train(args):
    torch.manual_seed(MODEL_SEED)
    cohorts, audit = load(args, "train")
    splits = [[], []]
    for cohort in cohorts.values():
        for seed, row, features in cohort:
            if len(features) > 1:
                splits[int(seed % 4 == 0)].append((features, targets(row)))
    (x, y, mask), validation = [batches(group, args.device) for group in splits]
    network = ContactValue().to(args.device)
    opt = torch.optim.AdamW(network.parameters(), lr=.0012, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 600, eta_min=.00008)
    history, best_score = [], float("inf")
    for step in range(1, 601):
        network.train()
        i = torch.randint(len(x), (32,), device=args.device)
        loss = objective(network, x[i] + .006 * torch.randn_like(x[i]), y[i], mask[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step % 20 == 0:
            network.eval()
            with torch.inference_mode():
                score = float(objective(network, *validation))
            history.append({"step": step, "loss": float(loss.detach()), "validation": score})
            if score < best_score:
                best_score, best_step = score, step
                best = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
    directory = root(args)
    torch.save({"model": best, "step": best_step, "hashes": identity(args.runs)}, directory / "head.pt")
    result = {"audit": audit, "potential": potentials(cohorts), "train_val": list(map(len, splits)),
              "seed": MODEL_SEED, "best_step": best_step, "history": history,
              "checkpoint": digest(directory / "head.pt")}
    write(directory / "training.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}), flush=True)


def aggregate(cohort, model=None, margin=None):
    pairs, modes, attempts = [], Counter(), []
    for seed, row, features in cohort:
        mode = row["selected"] if model is None else row["modes"][estimate(model, features, margin)]
        base, new = (metrics(row["traces"][str(key)]) for key in (0, mode))
        modes[MODES[mode]] += 1
        pairs.append({"base": base, "new": new})
        if mode:
            attempts.append({"seed": seed, "mode": MODES[mode], "base_floor": base["floor"],
                             "new_floor": new["floor"], "new_contact": new["contact_after_decision"]})
    summaries = {key: {**{field: sum(p[key][field] for p in pairs) for field in FIELDS},
                        "mean_last": float(np.mean([p[key]["last"] for p in pairs])),
                        "mean_floor": float(np.mean([p[key]["floor"] for p in pairs])),
                        "peak_lt83": sum(p[key]["peak"] < .83 for p in pairs)}
                 for key in ("base", "new")}
    return {"n": len(cohort), "modes": dict(modes), "attempts": attempts, **summaries,
            "paired": {f: paired_success([pairs], f, "new", "base") for f in FIELDS}}


def write(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def qualifies(gains):
    return min(gains) >= 0 and sum(gains) > 0


def differences(report):
    return [row["new"][field] - row["base"][field] for row in report.values() for field in ("final90", "final95")]


@torch.inference_mode()
def select(args):
    cohorts, audit = load(args, "dev")
    model = ContactValue().eval()
    path = root(args) / "head.pt"
    checkpoint = digest(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["hashes"] != identity(args.runs) or read(root(args) / "training.json")["checkpoint"] != checkpoint:
        raise ValueError("The network differs from the audited training record.")
    model.load_state_dict(payload["model"])
    scores = {m: {g: aggregate(rows, model, m) for g, rows in cohorts.items()} for m in MARGINS}
    deltas = {m: differences(row) for m, row in scores.items()}
    choice = max(deltas, key=lambda m: (qualifies(deltas[m]), min(deltas[m]), sum(deltas[m]), m))
    selected = {"margin": choice, "passed": qualifies(deltas[choice]), "checkpoint": checkpoint,
                "gains": deltas, "scores": scores, "audit": audit, "potential": potentials(cohorts)}
    write(root(args) / "selection.json", selected)
    print(json.dumps({k: v for k, v in selected.items() if k != "scores"}), flush=True)


def compare(args):
    cohorts, audit = load(args, "test")
    choice = read(root(args) / "selection.json")
    if digest(root(args) / "head.pt") != choice["checkpoint"]:
        raise ValueError("The frozen head changed after selection.")
    report = {g: aggregate(cohort) for g, cohort in cohorts.items()}
    passed = qualifies(differences(report))
    result = {"margin": choice["margin"], "development_passed": choice["passed"], "test_passed": passed,
              "use_contact": passed and choice["passed"], "audit": audit, "groups": report}
    write(root(args) / "paired.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "train", "select", "compare"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--simulator", type=Path)
    parser.add_argument("--split", choices=tuple(PROTOCOL))
    parser.add_argument("--boundary", type=int, choices=(150, 210))
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.action == "collect" and not (args.split and args.simulator and args.boundary and 0 <= args.shard < args.shards):
        parser.error("Collection requires split, simulator, boundary and valid shard.")
    ranges = [range(s, s + n) for groups in PROTOCOL.values() for s, n in groups.values()]
    assert len(set().union(*map(set, ranges))) == sum(map(len, ranges))
    torch.set_num_threads(1)
    {"collect": collect, "train": train, "select": select, "compare": compare}[args.action](args)
