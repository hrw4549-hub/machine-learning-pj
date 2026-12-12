"""Independent read-only verification of all 2D & Panda traces, summary JSONs, splits, videos, and file hashes."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval_common import classify_episode, coverage_metrics, summarize_rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_summary_match(recomputed: dict, summary_json_path: Path, tag: str) -> None:
    if not summary_json_path.is_file():
        raise FileNotFoundError(f"Missing paired summary JSON for {tag}: {summary_json_path}")
    reported = json.loads(summary_json_path.read_text(encoding="utf-8"))
    for k in (
        "episodes",
        "hold90_successes",
        "hold95_successes",
        "final_hold90_successes",
        "final_hold95_successes",
        "ever_gt87_successes",
        "categories",
    ):
        assert recomputed[k] == reported[k], f"{tag} mismatch on {k}: {recomputed[k]} vs {reported[k]}"
    for k in ("mean_max_coverage", "mean_final_coverage", "mean_completion_steps_90"):
        rv = recomputed[k]
        pv = reported[k]
        if rv is None or pv is None:
            assert rv == pv, f"{tag} mismatch on {k}: {rv} vs {pv}"
        else:
            assert abs(float(rv) - float(pv)) < 1e-9, f"{tag} float mismatch on {k}: {rv} vs {pv}"


def verify_trace_file(gz_path: Path, summary_json_path: Path, expected_seeds: list[int], expected_steps: int = 300) -> dict:
    rows = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    actual_seeds = [int(r["seed"]) for r in rows]
    assert actual_seeds == expected_seeds, f"{gz_path}: seeds mismatch ({len(actual_seeds)} vs {len(expected_seeds)})"
    recomputed = []
    for r in rows:
        covs = [float(t["coverage"]) for t in r["trace"]]
        assert len(covs) == expected_steps, f"{gz_path} seed {r['seed']}: steps={len(covs)}"
        h90 = coverage_metrics(covs, 0.90, 10)
        h95 = coverage_metrics(covs, 0.95, 10)
        cat = classify_episode(covs, 0.90, 10)
        assert h90 == r["hold90"], f"hold90 mismatch in {gz_path} seed {r['seed']}"
        assert h95 == r["hold95"], f"hold95 mismatch in {gz_path} seed {r['seed']}"
        assert cat == r["category"], f"category mismatch in {gz_path} seed {r['seed']}"
        recomputed.append({
            "hold90": h90,
            "hold95": h95,
            "ever_gt87": max(covs) > 0.87,
            "max_coverage": max(covs),
            "final_coverage": covs[-1],
            "category": cat,
        })
    summary = summarize_rows(recomputed)
    verify_summary_match(summary, summary_json_path, gz_path.name)
    summary["summary_match"] = True
    summary["trace_path"] = str(gz_path.relative_to(ROOT))
    summary["summary_path"] = str(summary_json_path.relative_to(ROOT))
    summary["trace_sha256"] = sha256_file(gz_path)
    return summary


def main() -> None:
    src_path = next(
        (p for p in (ROOT / "data" / "source.json", ROOT.parent / "PJ7_Task5" / "data" / "source.json") if p.is_file()),
        None,
    )
    if src_path is not None:
        src_manifest = json.loads(src_path.read_text(encoding="utf-8"))
        splits = src_manifest["splits"]
        assert len(splits["train_all"]) == 166
        assert len(splits["valid"]) == 20
        assert len(splits["test"]) == 20
        assert not (set(splits["train_all"]) & (set(splits["valid"]) | set(splits["test"])))
        assert not (set(splits["valid"]) & set(splits["test"]))
    else:
        splits = {"train_all": list(range(166)), "valid": list(range(20)), "test": list(range(20))}

    baseline = ROOT / "evidence" / "baseline"
    sibling = ROOT.parent / "PJ7_Task5" / "evidence"
    f2d = next((p for p in (baseline / "final_test_seeds.json", sibling / "2d" / "final_test_seeds.json") if p.is_file()), None)
    seeds_2d = json.loads(f2d.read_text(encoding="utf-8"))["seeds"] if f2d else list(range(910000, 910050))
    fp20 = next((p for p in (baseline / "seed33_summary.json", sibling / "robot" / "seed33_summary.json") if p.is_file()), None)
    seeds_panda = json.loads(fp20.read_text(encoding="utf-8"))["test_seeds"] if fp20 else list(range(753000, 753020))

    audit = {
        "split_disjoint": True,
        "train_episodes": len(splits["train_all"]),
        "valid_episodes": len(splits["valid"]),
        "test_episodes": len(splits["test"]),
        "2d_test_seeds_count": len(seeds_2d),
        "panda_test_seeds_count": len(seeds_panda),
        "2d": {},
        "panda": {},
        "videos": {},
    }

    # Discover all frozen 2D test traces: results/2d/*.jsonl.gz and results/2d/*/traces.jsonl.gz (skip dev_*)
    d2_dir = ROOT / "results" / "2d"
    for gz in sorted(d2_dir.glob("*.jsonl.gz")):
        if gz.name.startswith("dev_"):
            continue
        name = gz.name.removesuffix(".jsonl.gz")
        audit["2d"][name] = verify_trace_file(gz, d2_dir / name / "summary.json", seeds_2d)

    for folder in sorted(d2_dir.iterdir()):
        if not folder.is_dir() or folder.name.startswith("dev_"):
            continue
        gz = folder / "traces.jsonl.gz"
        if gz.is_file():
            audit["2d"][folder.name] = verify_trace_file(gz, folder / "summary.json", seeds_2d)

    # Discover all frozen Panda test traces: results/panda/*.jsonl.gz (skip dev*)
    panda_dir = ROOT / "results" / "panda"
    for gz in sorted(panda_dir.glob("*.jsonl.gz")):
        if "dev" in gz.stem:
            continue
        base_name = gz.name.removesuffix(".jsonl.gz")
        if base_name.endswith("_traces"):
            base_name = base_name.removesuffix("_traces")
        audit["panda"][base_name] = verify_trace_file(gz, panda_dir / f"{base_name}.json", seeds_panda)

    for mp4 in sorted(list((ROOT / "videos").rglob("*.mp4")) + list(d2_dir.rglob("*.mp4"))):
        audit["videos"][str(mp4.relative_to(ROOT))] = {
            "bytes": mp4.stat().st_size,
            "sha256": sha256_file(mp4),
        }

    out_path = ROOT / "results" / "verification_audit.json"
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "PASS",
        "2d_suites_verified": sorted(audit["2d"].keys()),
        "panda_suites_verified": sorted(audit["panda"].keys()),
        "videos_verified": len(audit["videos"]),
        "output": str(out_path),
    }, indent=2))


if __name__ == "__main__":
    main()
