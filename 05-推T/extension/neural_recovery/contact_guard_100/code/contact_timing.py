"""Learn when a stalled Push-T recovery benefits from a different contact."""

import argparse
from collections import Counter, deque
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

import contact_recovery as contact
import contact_transfer as fixed
from collect_recovery_blend import observe
from evaluate import Policy, STEPS
from evaluate_clean_stability import digest
from precision_transfer import OPENER, make_blend
from recovery_blend import predicted_overlap
from train_unified import known_tests

AGES = (22, 34, 46)
PROTOCOL = {
    "train": {150: (941000, 72), 210: (942000, 72)},
    "dev": {150: (943000, 36), 210: (944000, 36)},
    "test": {150: (945000, 48), 210: (946000, 48)},
}
PROFILES = (.015, .045, .075)
FEATURES = contact.FEATURES + 12
MODEL_SEED = 88013
UPDATES = 500


class TimingValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(FEATURES, 64), nn.LayerNorm(64), nn.SiLU(),
                                    nn.Dropout(.12), nn.Linear(64, 40), nn.SiLU(), nn.Linear(40, 7))

    def forward(self, features):
        return self.layers(features)


class TimedRecovery(contact.ContactRecovery):
    def reset(self, seed):
        super().reset(seed)
        self.sensors = deque(maxlen=self.blend.budget)
        self.last_contact = None

    def action(self, env, pose):
        if self.blend.age <= AGES[-1] and self.mode == 0:
            count = env.contact_substep_samples
            touched = self.last_contact is not None and count > self.last_contact
            self.last_contact = count
            guess = predicted_overlap(self.blend.base, pose)
            self.sensors.append((pose, guess, touched))
            self.history.append((pose, guess))
            return self.blend.action(env, pose)
        return super().action(env, pose)

    def decision(self, env, pose):
        old_features, routes = self.prepare(pose)
        if not routes:
            return None, routes
        touch_now = env.contact_substep_samples > self.last_contact
        recent = list(self.sensors)
        ages = [i for i, (_, _, touched) in enumerate(recent) if touched]
        since = 0 if touch_now else len(recent) - ages[-1] if ages else len(recent) + 1
        short = np.array([row[0] for row in recent[-8:]] + [pose])
        prior = recent[-17]
        distances = np.linalg.norm(short[:, :2] - short[:, 2:4], axis=1)
        pusher_motion = np.linalg.norm(np.diff(short[:, :2], axis=0), axis=1).sum()
        block_motion = np.linalg.norm(np.diff(short[:, 2:4], axis=0), axis=1).sum()
        progress = predicted_overlap(self.blend.base, pose)
        dynamic = np.asarray([self.blend.age / 50, float(bool(ages) or touch_now), min(since, 24) / 24,
                              (sum(r[2] for r in recent[-7:]) + touch_now) / 8,
                              pusher_motion * 20, block_motion * 20,
                              np.sin(pose[4] - prior[0][4]), distances[-1] * 20,
                              (distances[0] - distances[-1]) * 20, progress - prior[1],
                              max(r[1] for r in recent[-16:]) - progress,
                              float(self.blend.mode != 0)], dtype=np.float32)
        return np.concatenate((old_features[1:], np.broadcast_to(dynamic, (len(routes), len(dynamic)))), axis=1), routes


def probability_loss(raw, y):
    weights = y.new_tensor([.5, .5, 1., 1., 1.4, 1.4])
    binary = nn.functional.binary_cross_entropy_with_logits(raw[:, :6], y[:, :6], reduction="none")
    upweight = torch.where(y[:, :6] > .5, 1.5, 1.)
    regression = nn.functional.smooth_l1_loss(raw[:, 6].tanh(), y[:, 6], beta=.09)
    return (binary * weights * upweight).mean() + .70 * regression


@torch.inference_mode()
def pick(model, vectors, margin):
    if vectors is None:
        return None
    outputs = model(torch.from_numpy(np.asarray(vectors, dtype=np.float32)))
    base90, _, gain90, gain95, loss90, loss95 = outputs[:, :6].sigmoid().T
    score = .55 * gain90 + .40 * gain95 - .75 * loss90 - .55 * loss95 + .18 * outputs[:, 6].tanh()
    allowed = (loss90 < .25) & (loss95 < .30) & ((base90 < .70) | (gain95 >= .40))
    score = score.masked_fill(~allowed, -torch.inf)
    best = int(score.argmax())
    return best if score[best] > margin else None


def identity(runs):
    return {**fixed.identity(runs), "timing": digest(Path(__file__)),
            "fixed": digest(runs / "contact_transfer/head.pt")}


def directory(args):
    return args.runs / "contact_timing"


def branch(env, fork, copy_state, policy, rp, route, remaining):
    copy_state.sync_fork(env)
    copy_policy = deepcopy(policy, {id(rp): rp})
    copy_policy.select(route)
    start = fork.contact_substep_samples
    coverage = fixed.rollout(fork, copy_policy, remaining)
    return {"coverage": coverage, "contacts": fork.contact_substep_samples - start}


@torch.inference_mode()
def trial(env, fork, copy_state, rp, opener, blend, seed, boundary, neural, previous, margin):
    legal, opening = fixed.opening_pose(env, opener, rp, seed, boundary)
    if not legal:
        return None
    policy = TimedRecovery(blend, rp, opening)
    policy.reset(seed)
    decisions, outputs = [], {}
    baseline = []
    start = env.contact_substep_samples
    budget = STEPS - boundary
    for age in range(budget):
        pose = observe(env)
        if age in AGES and "adaptive" not in outputs:
            vectors, routes = policy.decision(env, pose)
            if routes and neural is None:
                alternatives = [branch(env, fork, copy_state, policy, rp, route, budget - age) for route in routes]
                decisions.append({"age": age, "modes": [r.mode for r in routes], "vectors": vectors.tolist(),
                                  "branches": alternatives})
            elif routes:
                selection = pick(neural, vectors, margin)
                if selection is not None:
                    route = routes[selection]
                    outputs["adaptive"] = {"age": age, "mode": route.mode,
                                           **branch(env, fork, copy_state, policy, rp, route, budget - age)}
        if age == contact.DECISION_AGE and previous is not None:
            features, routes = policy.prepare(pose)
            index = fixed.estimate(previous, features, .08)
            # The old policy only used the observation and history up to this age.
            if index:
                route = routes[index - 1]
                outputs["fixed"] = {"age": age, "mode": route.mode,
                                    **branch(env, fork, copy_state, policy, rp, route, budget - age)}
        env.execute_xy(policy.action(env, pose))
        baseline.append(float(env.coverage()))
    return {"baseline": {"coverage": baseline, "contacts": env.contact_substep_samples - start},
            "decisions": decisions, "outputs": outputs}


def collect(args):
    sys.path.insert(0, str(args.simulator.resolve() / "code"))
    from protocol import write_json
    from run_precision import make_simulators
    from simulation_state import LocalPreview

    out = directory(args) / args.split
    out.mkdir(parents=True, exist_ok=True)
    hashes = identity(args.runs)
    model, previous, margin, signature = None, None, None, None
    if args.split == "test":
        config = fixed.read(directory(args) / "selection.json")
        path = directory(args) / "head.pt"
        signature = digest(path)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["hashes"] != hashes or config["checkpoint"] != signature:
            raise ValueError("The timing model or dependencies differ from the locked protocol.")
        model = TimingValue().eval()
        model.load_state_dict(payload["model"])
        previous = fixed.ContactValue().eval()
        previous.load_state_dict(torch.load(args.runs / "contact_transfer/head.pt", map_location="cpu",
                                            weights_only=True)["model"])
        margin = config["margin"]
    env, fork, rp = make_simulators()
    clone = LocalPreview(fork)
    opener = Policy(args.runs / OPENER, 2)
    blend = make_blend(args.runs, STEPS - args.boundary)
    first, count = PROTOCOL[args.split][args.boundary]
    try:
        for i in range(args.shard, count, args.shards):
            seed = first + i
            path = out / f"{seed}.json.gz"
            if path.exists():
                continue
            row = trial(env, fork, clone, rp, opener, blend, seed, args.boundary, model, previous, margin)
            write_json(path, {"seed": seed, "boundary": args.boundary, "split": args.split,
                              "hashes": hashes, "checkpoint": signature, "trial": row})
            if row is None:
                print(seed, "unsafe", flush=True)
            else:
                print(seed, "times", [d["age"] for d in row["decisions"]], "fixed/adaptive",
                      {k: (v["age"], v["mode"]) for k, v in row["outputs"].items()}, flush=True)
    finally:
        env.close()
        fork.close()


def trace(entry, length):
    coverage = np.asarray(entry["coverage"])
    if not (coverage.shape == (length,) and ((coverage >= 0.) & (coverage <= 1.)).all()
            and entry["contacts"] >= 0):
        raise ValueError("Invalid physical rollout record.")


def load(args, split):
    directory_path = directory(args)
    hashes = identity(args.runs)
    checkpoint = digest(directory_path / "head.pt") if split == "test" else None
    excluded = known_tests(args.runs)
    results, audit = {}, Counter()
    for boundary, (start, count) in PROTOCOL[split].items():
        budget = STEPS - boundary
        rows = {}
        for seed in range(start, start + count):
            with gzip.open(directory_path / split / f"{seed}.json.gz", "rt", encoding="utf-8") as f:
                raw = json.load(f)
            if (raw["seed"], raw["boundary"], raw["split"], raw["hashes"], raw["checkpoint"]) != (
                    seed, boundary, split, hashes, checkpoint) or seed in excluded:
                raise ValueError(f"Unexpected source for {seed}.")
            row = raw["trial"]
            if row is None:
                audit[f"{boundary}/unsafe"] += 1
                continue
            trace(row["baseline"], budget)
            ages = [r["age"] for r in row["decisions"]]
            if ages != sorted(set(ages)) or not set(ages) <= set(AGES):
                raise ValueError("Unexpected decision times.")
            if ((split == "test" and ages) or (split != "test" and row["outputs"])
                    or not set(row["outputs"]) <= {"adaptive", "fixed"}):
                raise ValueError("An experiment used outcomes outside its split protocol.")
            for d in row["decisions"]:
                modes = d["modes"]
                vectors = np.asarray(d["vectors"])
                if (not modes or modes != sorted(set(modes)) or not set(modes) <= {1, 2, 3}
                        or vectors.shape != (len(modes), FEATURES) or not np.isfinite(vectors).all()
                        or len(d["branches"]) != len(modes)):
                    raise ValueError("Invalid candidate action or input.")
                audit[f"{boundary}/t{d['age']}"] += 1
                for entry in d["branches"]:
                    trace(entry, budget - d["age"])
            for name, output in row["outputs"].items():
                if (output["mode"] not in (1, 2, 3) or output["age"] not in
                        ((contact.DECISION_AGE,) if name == "fixed" else AGES)):
                    raise ValueError("Unexpected executed route.")
                trace(output, budget - output["age"])
            audit[f"{boundary}/valid"] += 1
            rows[seed] = row
        results[boundary] = rows
    return results, dict(audit)


def with_prefix(base, age, entry):
    return {"coverage": base["coverage"][:age] + entry["coverage"],
            "contacts": entry["contacts"]}


def labels(row):
    base = fixed.metrics(row["baseline"])
    for d in row["decisions"]:
        for vector, entry in zip(d["vectors"], d["branches"]):
            alt = fixed.metrics(with_prefix(row["baseline"], d["age"], entry))
            y90, y95 = base["final90"], base["final95"]
            a90, a95 = alt["final90"], alt["final95"]
            yield vector, [y90, y95, a90 and not y90, a95 and not y95,
                           y90 and not a90, y95 and not a95, alt["floor"] - base["floor"]]


def train(args):
    torch.manual_seed(MODEL_SEED)
    rows, audit = load(args, "train")
    groups = [{}, {}]
    for cohort in rows.values():
        for seed, row in cohort.items():
            if pairs := list(labels(row)):
                groups[int(seed % 4 == 0)][seed] = pairs
    def flatten(group):
        x, y = zip(*(pair for batch in group.values() for pair in batch))
        return (torch.as_tensor(np.asarray(x, dtype=np.float32), device=args.device),
                torch.as_tensor(np.asarray(y, dtype=np.float32), device=args.device))
    (x, y), val = map(flatten, groups)
    network = TimingValue().to(args.device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.0012, weight_decay=.04)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, UPDATES, eta_min=.00008)
    best, history = float("inf"), []
    for step in range(1, UPDATES + 1):
        ids = torch.randint(len(x), (64,), device=args.device)
        network.train()
        loss = probability_loss(network(x[ids] + .006 * torch.randn_like(x[ids])), y[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 20 == 0:
            network.eval()
            with torch.inference_mode():
                validation = float(probability_loss(network(val[0]), val[1]))
            history.append({"step": step, "loss": float(loss.detach()), "validation": validation})
            if validation < best:
                best, best_step = validation, step
                weights = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
    path = directory(args) / "head.pt"
    torch.save({"model": weights, "hashes": identity(args.runs), "step": best_step}, path)
    result = {"audit": audit, "scenes": list(map(len, groups)), "branches": [len(x), len(val[0])],
              "labels": y[:, :6].sum(0).int().tolist(), "best_step": best_step,
              "history": history, "checkpoint": digest(path), "seed": MODEL_SEED}
    fixed.write(path.with_name("training.json"), result)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}), flush=True)


def counterfactual(model, row, margin):
    for decision in row["decisions"]:
        chosen = pick(model, decision["vectors"], margin)
        if chosen is not None:
            return {"age": decision["age"], "mode": decision["modes"][chosen], **decision["branches"][chosen]}
    return None


def aggregate(rows, selector):
    pairs, movements, cases = [], Counter(), []
    for seed, row in rows.items():
        original = row["baseline"]
        alternative = selector(row)
        base = fixed.metrics(original)
        new = base if alternative is None else fixed.metrics(with_prefix(original, alternative["age"], alternative))
        pairs.append({"base": base, "new": new})
        if alternative is not None:
            movements[str(alternative["age"])] += 1
            cases.append({"seed": seed, "age": alternative["age"], "mode": contact.MODES[alternative["mode"]],
                          "from": base["floor"], "to": new["floor"]})
    def summarize(key):
        return {**{f: sum(row[key][f] for row in pairs) for f in fixed.FIELDS},
                "mean_last": float(np.mean([row[key]["last"] for row in pairs])),
                "mean_floor": float(np.mean([row[key]["floor"] for row in pairs]))}
    return {"n": len(rows), "times": dict(movements), "cases": cases, "base": summarize("base"),
            "new": summarize("new"), "paired": {f: fixed.paired_success([pairs], f, "new", "base") for f in fixed.FIELDS}}


def potentials(rows):
    output = {}
    for boundary, scenes in rows.items():
        outcomes = Counter()
        for row in scenes.values():
            base = fixed.metrics(row["baseline"])
            for key in ("final90", "final95"):
                outcomes[f"base/{key}"] += base[key]
            for d in row["decisions"]:
                alternatives = [fixed.metrics(with_prefix(row["baseline"], d["age"], b)) for b in d["branches"]]
                for key in ("final90", "final95"):
                    outcomes[f"{d['age']}/{key}/rescue"] += not base[key] and any(a[key] for a in alternatives)
                    outcomes[f"{d['age']}/{key}/risk"] += base[key] and any(not a[key] for a in alternatives)
            for key in ("final90", "final95"):
                outcomes["any/" + key] += base[key] or any(
                    fixed.metrics(with_prefix(row["baseline"], d["age"], b))[key]
                    for d in row["decisions"] for b in d["branches"])
        output[boundary] = dict(outcomes)
    return output


@torch.inference_mode()
def select(args):
    rows, audit = load(args, "dev")
    directory_path = directory(args)
    checkpoint = directory_path / "head.pt"
    checksum = digest(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (saved["hashes"] != identity(args.runs)
            or fixed.read(directory_path / "training.json")["checkpoint"] != checksum):
        raise ValueError("The network differs from the training audit.")
    network = TimingValue().eval()
    network.load_state_dict(saved["model"])
    results = {margin: {b: aggregate(cohort, lambda row: counterfactual(network, row, margin))
                        for b, cohort in rows.items()} for margin in PROFILES}
    differences = {m: fixed.differences(reps) for m, reps in results.items()}
    def rank(m):
        gains = differences[m]
        edits = sum(sum(group["times"].values()) for group in results[m].values())
        return (fixed.qualifies(gains), edits > 0, min(gains), sum(gains), m)
    chosen = max(results, key=rank)
    result = {"margin": chosen, "passed": fixed.qualifies(differences[chosen]), "audit": audit,
              "results": results, "differences": differences, "potential": potentials(rows), "checkpoint": checksum}
    fixed.write(directory_path / "selection.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "results"}), flush=True)


def compare(args):
    rows, audit = load(args, "test")
    path = directory(args)
    frozen = fixed.read(path / "selection.json")
    if frozen["checkpoint"] != digest(path / "head.pt"):
        raise ValueError("Adaptive network changed after freezing.")
    report = {name: {b: aggregate(cohort, lambda row: row["outputs"].get(name)) for b, cohort in rows.items()}
              for name in ("fixed", "adaptive")}
    passed = fixed.qualifies(fixed.differences(report["adaptive"]))
    result = {"margin": frozen["margin"], "audit": audit, "development_passed": frozen["passed"],
              "test_passed": passed, "use": passed and frozen["passed"], "groups": report}
    fixed.write(path / "paired.json", result)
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
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.action == "collect" and not (args.split and args.boundary and args.simulator
                                         and 0 <= args.shard < args.shards):
        parser.error("Collection requires split, boundary, simulator, and a valid shard.")
    ranges = [range(s, s + n) for groups in PROTOCOL.values() for s, n in groups.values()]
    assert len(set().union(*map(set, ranges))) == sum(map(len, ranges))
    torch.set_num_threads(1)
    {"collect": collect, "train": train, "select": select, "compare": compare}[args.action](args)
