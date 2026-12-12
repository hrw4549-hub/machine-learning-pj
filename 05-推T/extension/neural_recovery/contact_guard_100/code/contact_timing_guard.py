"""Use the timing model as a protection filter for the prior contact scorer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import contact_timing as timing
import contact_transfer as fixed
from evaluate_clean_stability import digest

MARGINS = (.04, .08, .12)
TEST = {150: (947000, 48), 210: (948000, 48)}
SOURCE = timing.directory


def root(args):
    return args.runs / "contact_timing_guard"


def previous_model(runs):
    model = fixed.ContactValue().eval()
    model.load_state_dict(torch.load(runs / "contact_transfer/head.pt",
                                     map_location="cpu", weights_only=True)["model"])
    return model


def selector(previous):
    @torch.inference_mode()
    def choose(risk, vectors, margin):
        if vectors is None:
            return None
        data = torch.as_tensor(np.asarray(vectors, dtype=np.float32))
        motion = data[:, :timing.contact.FEATURES]
        keep = motion[0].clone()
        keep[24:35] = 0.
        keep[24] = 1.
        prediction = previous(torch.cat((keep[None], motion), dim=0)).sigmoid()
        p90, p95 = risk(data)[:, 4:6].sigmoid().T
        values = prediction @ prediction.new_tensor([.43, .42, .15])
        score = values[1:] - values[0]
        allowed = (p90 < .30) & (p95 < .30) & (prediction[1:, 0] + .05 >= prediction[0, 0])
        score = score.masked_fill(~allowed, -torch.inf)
        best = int(score.argmax())
        if prediction[0, 1] >= .65 or score[best] <= margin:
            return None
        return best
    return choose


def identity(runs):
    return {**timing.identity(runs), "guard": digest(Path(__file__))}


def lock(args):
    rows, audit = timing.load(args, "dev")
    risk_path = SOURCE(args) / "head.pt"
    payload = torch.load(risk_path, map_location="cpu", weights_only=True)
    if payload["hashes"] != timing.identity(args.runs):
        raise ValueError("Unexpected timing checkpoint.")
    model = timing.TimingValue().eval()
    model.load_state_dict(payload["model"])
    timing.pick = selector(previous_model(args.runs))
    results = {margin: {b: timing.aggregate(c, lambda row: timing.counterfactual(model, row, margin))
                        for b, c in rows.items()} for margin in MARGINS}
    differences = {m: fixed.differences(r) for m, r in results.items()}
    def rank(m):
        changes = differences[m]
        edits = sum(sum(r["times"].values()) for r in results[m].values())
        return fixed.qualifies(changes), edits > 0, min(changes), sum(changes), m
    chosen = max(differences, key=rank)
    output = root(args)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "head.pt"
    torch.save({**payload, "hashes": identity(args.runs), "risk_source": digest(risk_path)}, checkpoint)
    selected = {"margin": chosen, "passed": fixed.qualifies(differences[chosen]), "results": results,
                "differences": differences, "audit": audit, "checkpoint": digest(checkpoint)}
    fixed.write(output / "selection.json", selected)
    print(json.dumps({k: v for k, v in selected.items() if k != "results"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "collect", "compare"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--simulator", type=Path)
    parser.add_argument("--split", choices=("test",), default="test")
    parser.add_argument("--boundary", type=int, choices=(150, 210))
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "lock":
        lock(args)
    else:
        timing.pick = selector(previous_model(args.runs))
        timing.PROTOCOL["test"] = TEST
        timing.directory = root
        base_identity = timing.identity
        timing.identity = lambda runs: {**base_identity(runs), "guard": digest(Path(__file__))}
        if args.action == "collect":
            if not (args.simulator and args.boundary and 0 <= args.shard < args.shards):
                parser.error("Collection requires a simulator, boundary and valid shard.")
            timing.collect(args)
        else:
            timing.compare(args)
