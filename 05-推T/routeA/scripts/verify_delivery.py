"""Self-contained independent audit and manifest generator for PJ7_Task5_RouteA_82k_Delivery."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def coverage_metrics(coverages: Sequence[float], threshold: float, hold_steps: int = 10) -> Dict[str, object]:
    streak = 0
    longest = 0
    completion = None
    for step, cov in enumerate(coverages, start=1):
        streak = streak + 1 if cov >= threshold else 0
        if streak > longest:
            longest = streak
        if completion is None and streak >= hold_steps:
            completion = step
    return {
        "success": completion is not None,
        "completion_steps": completion,
        "longest_streak": longest,
        "final_streak": streak,
        "final_hold_success": streak >= hold_steps,
    }


def classify_episode(coverages: Sequence[float], threshold: float = 0.90, hold_steps: int = 10) -> str:
    m = coverage_metrics(coverages, threshold, hold_steps)
    if m["final_hold_success"]:
        return "held_at_end"
    if m["success"]:
        return "held_then_lost"
    if max(coverages) >= threshold:
        return "reached_not_held"
    return "never_reached"


def summarize_rows(rows: List[Dict[str, object]]) -> Dict[str, object]:
    n = len(rows)
    h90_steps = [float(r["hold90"]["completion_steps"]) for r in rows if r["hold90"]["success"]]
    return {
        "episodes": n,
        "hold90_successes": sum(1 for r in rows if r["hold90"]["success"]),
        "hold95_successes": sum(1 for r in rows if r["hold95"]["success"]),
        "final_hold90_successes": sum(1 for r in rows if r["hold90"]["final_hold_success"]),
        "final_hold95_successes": sum(1 for r in rows if r["hold95"]["final_hold_success"]),
        "ever_gt87_successes": sum(1 for r in rows if float(r["max_coverage"]) > 0.87),
        "mean_max_coverage": sum(float(r["max_coverage"]) for r in rows) / n,
        "mean_final_coverage": sum(float(r["final_coverage"]) for r in rows) / n,
        "mean_completion_steps_90": (sum(h90_steps) / len(h90_steps)) if h90_steps else None,
        "categories": {
            cat: sum(1 for r in rows if r.get("category") == cat)
            for cat in ("held_at_end", "held_then_lost", "reached_not_held", "never_reached")
        },
    }


def load_expected_seeds() -> tuple[list[int], list[int], list[int]]:
    sibling = ROOT.parent / "PJ7_Task5" / "evidence"
    if (sibling / "2d" / "final_test_seeds.json").is_file():
        seeds_2d = json.loads((sibling / "2d" / "final_test_seeds.json").read_text(encoding="utf-8"))["seeds"]
    else:
        seeds_2d = list(range(910000, 910050))
    if (sibling / "robot" / "seed33_summary.json").is_file():
        seeds_panda20 = json.loads((sibling / "robot" / "seed33_summary.json").read_text(encoding="utf-8"))["test_seeds"]
    else:
        seeds_panda20 = list(range(753000, 753020))
    seeds_panda100 = list(range(767000, 767100))
    return seeds_2d, seeds_panda20, seeds_panda100


def verify_summary_match(recomputed: dict, summary_json_path: Path, tag: str) -> None:
    if not summary_json_path.is_file():
        raise FileNotFoundError(f"Missing paired summary JSON for {tag}: {summary_json_path}")
    reported = json.loads(summary_json_path.read_text(encoding="utf-8-sig"))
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
    summary["trace_path"] = str(gz_path.relative_to(ROOT)).replace("\\", "/")
    summary["summary_path"] = str(summary_json_path.relative_to(ROOT)).replace("\\", "/")
    summary["trace_sha256"] = sha256_file(gz_path)
    return summary


def main() -> None:
    seeds_2d, seeds_panda20, seeds_panda100 = load_expected_seeds()

    audit = {
        "bundle": ROOT.name,
        "2d_test_seeds_count": len(seeds_2d),
        "panda20_test_seeds_count": len(seeds_panda20),
        "panda100_test_seeds_count": len(seeds_panda100),
        "checkpoint_verified": False,
        "2d": {},
        "panda_20": {},
        "panda_100": {},
        "videos": {},
    }

    hashes = json.loads((ROOT / "evidence" / "model_hashes.json").read_text(encoding="utf-8-sig"))
    ckpt_path = ROOT / "checkpoints" / "act_dualview_routeA_v3_82k_seed33" / "best.pt"
    assert ckpt_path.is_file(), f"Missing delivered checkpoint: {ckpt_path}"
    ckpt_sha = sha256_file(ckpt_path)
    assert ckpt_sha == hashes["act_dualview_routeA_v3_82k_seed33"]["sha256"], (
        f"Checkpoint SHA mismatch: {ckpt_sha} vs {hashes['act_dualview_routeA_v3_82k_seed33']['sha256']}"
    )
    audit["checkpoint_verified"] = True
    audit["checkpoint_sha256"] = ckpt_sha

    d2_dir = ROOT / "evidence" / "2d"
    for folder in sorted(d2_dir.iterdir()):
        if folder.is_dir() and (folder / "traces.jsonl.gz").is_file():
            audit["2d"][folder.name] = verify_trace_file(folder / "traces.jsonl.gz", folder / "summary.json", seeds_2d)

    p20_dir = ROOT / "evidence" / "panda_20"
    for gz in sorted(p20_dir.glob("*.jsonl.gz")):
        base_name = gz.name.removesuffix(".jsonl.gz").removesuffix("_traces")
        audit["panda_20"][base_name] = verify_trace_file(gz, p20_dir / f"{base_name}.json", seeds_panda20)

    p100_dir = ROOT / "evidence" / "panda_100"
    for gz in sorted(p100_dir.glob("*.jsonl.gz")):
        base_name = gz.name.removesuffix(".jsonl.gz").removesuffix("_traces")
        audit["panda_100"][base_name] = verify_trace_file(gz, p100_dir / f"{base_name}.json", seeds_panda100)

    for mp4 in sorted((ROOT / "videos").glob("*.mp4")):
        assert mp4.stat().st_size > 50_000, f"Empty/corrupt video: {mp4}"
        audit["videos"][mp4.name] = {"bytes": mp4.stat().st_size, "sha256": sha256_file(mp4)}

    assert len(audit["2d"]) == 3, f"Expected 3 2D suites, got {len(audit['2d'])}"
    assert len(audit["panda_20"]) == 3, f"Expected 3 Panda-20 suites, got {len(audit['panda_20'])}"
    assert len(audit["panda_100"]) == 2, f"Expected 2 Panda-100 suites, got {len(audit['panda_100'])}"
    assert len(audit["videos"]) == 4, f"Expected 4 showcase videos, got {len(audit['videos'])}"

    (ROOT / "evidence" / "audit_report.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    manifest_files = []
    total_bytes = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.name == "manifest.json" or "__pycache__" in p.parts:
            continue
        sz = p.stat().st_size
        total_bytes += sz
        manifest_files.append({
            "path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "bytes": sz,
            "sha256": sha256_file(p),
        })

    manifest = {
        "package": ROOT.name,
        "primary_model": "ACT++ Dual-View Route A v3 (seed 33 @ 82k)",
        "audit_status": "PASS",
        "file_count": len(manifest_files),
        "total_bytes": total_bytes,
        "files": manifest_files,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps({
        "status": "PASS",
        "checkpoint_verified": audit["checkpoint_verified"],
        "2d_suites": sorted(audit["2d"].keys()),
        "panda_20_suites": sorted(audit["panda_20"].keys()),
        "panda_100_suites": sorted(audit["panda_100"].keys()),
        "videos": len(audit["videos"]),
        "manifest_files": manifest["file_count"],
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }, indent=2))


if __name__ == "__main__":
    main()
