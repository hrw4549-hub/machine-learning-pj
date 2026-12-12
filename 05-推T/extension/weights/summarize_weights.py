"""Validate the paired Panda rollouts and freeze the development winner."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import digest, write_json
from summarize import contrast, read_json, recompute, summarize

from eval_weights import CANDIDATES, CONDITION, SEEDS


def load_stage(root, split, expected_weights, selection_sha):
    manifests = sorted((root / split).glob("shard*/run_*.json"))
    if not manifests:
        raise ValueError(f"No run manifests for {split}")
    methods = {name: {} for name in expected_weights}
    hashes, initials = {}, {}
    signature = None
    for path in manifests:
        run = read_json(path)
        if run["split"] != split or run["eval_condition"] != CONDITION or run["selection_sha256"] != selection_sha:
            raise ValueError(f"Unexpected rollout protocol at {path}")
        expected_seeds = list(SEEDS[split])[run["shard"]::run["shards"]]
        if run["seeds"] != expected_seeds:
            raise ValueError(f"Unexpected seeds at {path}")
        common = {k: v for k, v in run.items() if k not in {"seeds", "shard", "weights_sha256"}}
        if signature is None:
            signature = common
        if common != signature:
            raise ValueError(f"Run settings differ at {path}")
        for name, fingerprint in run["weights_sha256"].items():
            if name not in methods or hashes.setdefault(name, fingerprint) != fingerprint:
                raise ValueError(f"Unexpected checkpoint identity at {path}")
            for seed in expected_seeds:
                if seed in methods[name]:
                    raise ValueError(f"Duplicate rollout for {name}, {seed}")
                row = read_json(path.parent / f"{seed}_{name}.json.gz")
                if (row["condition"], row["seed"], row["weight"], row["weight_sha256"]) != (
                        CONDITION, seed, name, fingerprint):
                    raise ValueError(f"Rollout identity mismatch for {name}, {seed}")
                if initials.setdefault(seed, row["initial_state"]) != row["initial_state"]:
                    raise ValueError(f"Paired initial states differ at {seed}")
                summary = recompute(row)
                summary["last10_min"] = min(step["coverage"] for step in row["trace"][-10:])
                methods[name][seed] = summary
    for name, rows in methods.items():
        if set(rows) != set(SEEDS[split]):
            raise ValueError(f"Incomplete {split} results for {name}: {len(rows)}/{len(SEEDS[split])}")
    return methods, hashes, signature


def compare_methods(methods):
    profiles = {name: {**summarize(rows),
                       "mean_last10_min": mean(r["last10_min"] for r in rows.values())}
                for name, rows in methods.items()}
    pairs = {"baseline_to_" + name: contrast(methods["baseline"], methods[name])
             for name in methods if name != "baseline"}
    for step in (300, 900):
        a, b = f"uniform-{step}", f"targeted-{step}"
        if a in methods and b in methods:
            pairs[f"{a}_to_{b}"] = contrast(methods[a], methods[b])
    return profiles, pairs


def decide(profiles, hashes):
    baseline = profiles["baseline"]
    eligible = [name for name in CANDIDATES
                if profiles[name]["final95"] >= baseline["final95"] + 3
                and profiles[name]["final90"] >= baseline["final90"]]

    def score(name):
        profile = profiles[name]
        return profile["final95"], profile["final90"], profile["mean_last10_min"], -int(name.split("-")[1])

    selected = max(eligible, key=score) if eligible else None
    return {"selected": selected, "eligible": eligible,
            "confirmation_sha256": {key: hashes[key] for key in ("baseline", selected)} if selected else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "confirmation"), required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    selection_path = root / "selection.json"
    keys = ("baseline", *CANDIDATES)
    selection_sha = None
    if args.split == "confirmation":
        selection = read_json(selection_path)
        if not selection["selected"]:
            raise ValueError("No checkpoint passed development")
        keys = ("baseline", selection["selected"])
        selection_sha = digest(selection_path)
    rows, hashes, settings = load_stage(root, args.split, keys, selection_sha)
    if args.split == "confirmation" and hashes != selection["confirmation_sha256"]:
        raise ValueError("Confirmation checkpoint fingerprint differs from the frozen selection")
    profiles, pairs = compare_methods(rows)
    summary = {"protocol": settings, "weights_sha256": hashes, "profiles": profiles, "contrasts": pairs}
    if args.split == "development":
        decision = decide(profiles, hashes)
        summary["decision"] = decision
        if selection_path.exists() and read_json(selection_path) != decision:
            raise ValueError("Existing development decision differs")
        if not selection_path.exists():
            write_json(selection_path, decision)
    write_json(root / f"{args.split}_summary.json", summary)
    for name, profile in profiles.items():
        print(f"{name}: final95 {profile['final95']}/{profile['n']}, "
              f"final90 {profile['final90']}/{profile['n']}, mean last-10 min {profile['mean_last10_min']:.4f}")
    if args.split == "development":
        print(f"Selected: {decision['selected']}")


if __name__ == "__main__":
    main()

