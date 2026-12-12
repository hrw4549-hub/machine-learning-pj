"""Audit common-seed traces and summarize success levels and between-cohort variation."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np
import torch

from evaluate import GROUPS, REPLICATION_SPLITS, STEPS
from evaluate_clean_stability import HASHES, METHODS, ROUNDS, digest
from train_unified import known_tests

METRICS = ("process90", "process95", "final90", "final95")
INIT_FIELDS = ("tip_xyz", "block_xyz", "block_rotation", "sampled_yaw")
LABELS = {"gru": "原单 GRU", "route_a_82k": "杨同学 82k"}


def audit_seeds(args, protocol):
    cohorts = protocol["rounds"]
    assigned = [seed for seeds in cohorts.values() for seed in seeds]
    if cohorts != ROUNDS or len(assigned) != len(set(assigned)):
        raise ValueError("Incorrect or duplicate scene seeds.")
    archive = args.output.parent
    with np.load(archive / "data/windows.npz") as file:
        used = set(file["seed"].tolist())
    used.update(known_tests(archive))
    base = torch.load(archive / "entry/short_only.pt", weights_only=True, map_location="cpu")
    used.update(base["config"]["train_seeds"])
    for start, _, _ in REPLICATION_SPLITS.values():
        used.update(range(start, start + 200 * len(GROUPS)))
    directories = ("evidence", "checkpoints")
    sources = [p for folder in directories for p in (args.peer / folder).rglob("*.json")]
    fields = {"seed", "scene_seed", "train_seed", "seeds", "train_seeds", "test_seeds", "val_seeds",
              "dev_seeds", "eval_seeds", "scene_seeds", "seed_start"}
    ranges = []

    def visit(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in fields:
                    entries = value if isinstance(value, list) else [value]
                    used.update(s for s in entries if isinstance(s, int) and not isinstance(s, bool))
                if key == "seed_range" and isinstance(value, list) and len(value) == 2:
                    if all(isinstance(s, int) for s in value):
                        ranges.append(tuple(value))
                visit(value)
        elif isinstance(obj, list):
            for value in obj:
                visit(value)

    for source in sources:
        visit(json.loads(source.read_text(encoding="utf-8-sig")))
    if used.intersection(assigned) or any(low <= s <= high for low, high in ranges for s in assigned):
        raise ValueError("Test seeds overlap known project or supplied peer metadata.")
    return {"unique_test_seeds": len(assigned), "peer_metadata_json_files": len(sources),
            "explicit_peer_seed_ranges": ranges}


def read_episode(path, method, seed, manifest_hash, read, metrics):
    row = read(path)
    if (row["seed"], row["method"], row["protocol_sha256"]) != (seed, method, manifest_hash):
        raise ValueError(f"Unexpected trace provenance: {path}")
    trace = row["trace"]
    if [s["step"] for s in trace] != list(range(1, STEPS + 1)):
        raise ValueError(f"Incomplete episode: {path}")
    coverage = np.array([item["coverage"] for item in trace])
    if not ((coverage >= 0) & (coverage <= 1)).all():
        raise ValueError(f"Invalid coverage: {path}")
    track = np.array([s["target_xy"] for s in trace]) - np.array([s["tip_xyz"][:2] for s in trace])
    if not np.isfinite(track).all():
        raise ValueError(f"Invalid trajectory: {path}")
    result = {}
    for threshold in (.90, .95):
        evaluated = metrics(coverage, threshold)
        suffix = round(threshold * 100)
        result[f"process{suffix}"] = evaluated["success"]
        result[f"final{suffix}"] = evaluated["final"]
    result.update(last_coverage=float(coverage[-1]), peak=float(coverage.max()),
                  track_error_mm=float(np.linalg.norm(track, axis=1).mean() * 1000))
    return result, row["initial_state"]


def scoreboard(rows):
    return {"n": len(rows), **{key: sum(row[key] for row in rows) for key in METRICS},
            "mean_final": mean(row["last_coverage"] for row in rows),
            "final_lt5": sum(row["last_coverage"] < .05 for row in rows),
            "mean_track_error_mm": mean(row["track_error_mm"] for row in rows)}


def paired_success(cohorts, field, first, second):
    delta = np.asarray([[int(row[first][field]) - int(row[second][field]) for row in group]
                        for group in cohorts])
    rng = np.random.default_rng(6905)
    samples = np.vstack([row[rng.integers(0, len(row), (10000, len(row)))].mean(1) for row in delta])
    low, high = np.quantile(samples.mean(0), [.025, .975])
    return {"first_only": int((delta == 1).sum()), "second_only": int((delta == -1).sum()),
            "difference": float(delta.mean()), "bootstrap95": [float(low), float(high)]}


def infer(cohorts, field):
    result = paired_success(cohorts, field, "gru", "route_a_82k")
    return {"gru_only": result["first_only"], "route_a_only": result["second_only"],
            "gru_minus_route_a": result["difference"], "bootstrap95": result["bootstrap95"]}


def report_markdown(result):
    lines = [
        "# 无扰动 Panda Push-T 四批配对复验", "",
        "原单 GRU 使用 short_only.pt，杨同学方案使用 Route A v3 @ 82k 交付权重。四批各 75 局，每局 300 步，两边逐局使用相同的初态、Panda 伺服和 MuJoCo 环境。"
        "原单 GRU 输入仿真位姿并执行每块前两步，杨同学策略输入双视角图像和末端位置并执行每块前四步。两份模型均冻结。", "",
        "过程成功要求任意连续十步达标，终态成功要求最后十步达标。平均末步覆盖率取第 300 步。", "",
        "| 测试批次 | 模型 | 过程 90% | 过程 95% | 终态 90% | 终态 95% | 平均末步覆盖率 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for group, by_method in (*result["rounds"].items(), ("合计", result["pooled"])):
        for method in METHODS:
            row = by_method[method]
            values = " | ".join(f"{row[key]}/{row['n']}" for key in METRICS)
            lines.append(f"| {group} | {LABELS[method]} | {values} | {row['mean_final']:.2%} |")
    lines.extend(("", "## 跨批波动", "",
                  "每项列出四轮成功率的样本标准差和最低成功率。配对差按四批内分别重采样，共 10,000 次。差值以原单 GRU 减杨同学 82k 计算。", "",
                  "| 指标 | 原 GRU 标准差／最低 | 82k 标准差／最低 | 配对差及 95% 区间 |",
                  "|---|---:|---:|---:|"))
    for metric in METRICS:
        values = []
        for method in METHODS:
            stat = result["stability"][method][metric]
            values.append(f"{stat['sd'] * 100:.2f} 个百分点／{stat['min']:.1%}")
        pair = result["paired"][metric]
        low, high = (v * 100 for v in pair["bootstrap95"])
        values.append(f"{pair['gru_minus_route_a'] * 100:+.2f} [{low:+.2f}, {high:+.2f}] 个百分点")
        lines.append(f"| {metric} | {' | '.join(values)} |")
    lines.extend(("", "种子及逐局复算记录见 [summary.json](summary.json)。"))
    return "\n".join(lines) + "\n"


def summarize(args):
    sys.path.insert(0, str(args.simulator / "code"))
    from protocol import metrics, read, write_json

    path = args.output / "protocol.json"
    frozen = read(path)
    if frozen["checkpoints_sha256"] != HASHES or frozen["disturbance"]:
        raise ValueError("Unexpected model hashes or disturbance.")
    audit = audit_seeds(args, frozen)
    manifest_hash = digest(path)
    differences = Counter()
    rounds, per_seed = {}, {}
    for name, seeds in ROUNDS.items():
        records = []
        for method in METHODS:
            present = {int(q.name.split(".")[0]) for q in (args.output / name / method).glob("*.json.gz")}
            if present != set(seeds):
                raise ValueError(f"Unexpected seeds in {name}/{method}.")
        for seed in seeds:
            row, states = {}, {}
            for method in METHODS:
                file = args.output / name / method / f"{seed}.json.gz"
                row[method], states[method] = read_episode(file, method, seed, manifest_hash, read, metrics)
            for field in INIT_FIELDS:
                err = float(np.max(np.abs(np.asarray(states["gru"][field]) - states["route_a_82k"][field])))
                if not np.isfinite(err) or err > 1e-8:
                    raise ValueError(f"Initial state differs at seed {seed} in {field}: {err}")
                differences[field] = max(differences[field], err)
            records.append({"seed": seed, **row})
        per_seed[name] = records
        rounds[name] = {method: scoreboard([x[method] for x in records]) for method in METHODS}
    pooled = {method: scoreboard([r[method] for rows in per_seed.values() for r in rows]) for method in METHODS}
    stability = {}
    for method in METHODS:
        stability[method] = {}
        for key in (*METRICS, "mean_final"):
            rates = [r[method][key] if key == "mean_final" else r[method][key] / r[method]["n"]
                     for r in rounds.values()]
            stability[method][key] = {"rates": rates, "sd": stdev(rates), "min": min(rates), "max": max(rates)}
    result = {"protocol_sha256": manifest_hash, "audit": audit, "max_initial_delta": dict(differences),
              "rounds": rounds, "pooled": pooled, "stability": stability,
              "paired": {key: infer(list(per_seed.values()), key) for key in METRICS}, "per_seed": per_seed}
    write_json(args.output / "summary.json", result)
    (args.output / "RESULTS.md").write_text(report_markdown(result), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "per_seed"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--peer", type=Path, required=True)
    parser.add_argument("--simulator", type=Path, required=True)
    summarize(parser.parse_args())

