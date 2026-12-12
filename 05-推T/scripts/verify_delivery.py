"""Self-contained independent audit and manifest generator for PJ7_Task5_Improved_Delivery."""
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


def load_expected_seeds() -> tuple[list[int], list[int]]:
    sibling = ROOT.parent / "PJ7_Task5" / "evidence"
    if (sibling / "2d" / "final_test_seeds.json").is_file():
        seeds_2d = json.loads((sibling / "2d" / "final_test_seeds.json").read_text(encoding="utf-8"))["seeds"]
    else:
        seeds_2d = list(range(910000, 910050))
    if (sibling / "robot" / "seed33_summary.json").is_file():
        seeds_panda = json.loads((sibling / "robot" / "seed33_summary.json").read_text(encoding="utf-8"))["test_seeds"]
    else:
        seeds_panda = list(range(753000, 753020))
    return seeds_2d, seeds_panda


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
    seeds_2d, seeds_panda = load_expected_seeds()

    audit = {
        "bundle": ROOT.name,
        "2d_test_seeds_count": len(seeds_2d),
        "panda_test_seeds_count": len(seeds_panda),
        "checkpoint_verified": False,
        "2d": {},
        "panda": {},
        "figures": {},
        "videos": {},
    }

    # 1. Verify primary delivered checkpoint SHA-256 against model_hashes.json
    hashes = json.loads((ROOT / "evidence" / "model_hashes.json").read_text(encoding="utf-8-sig"))
    ckpt_path = ROOT / "checkpoints" / "act_plus_v2_hold960_50k_seed33" / "best.pt"
    assert ckpt_path.is_file(), f"Missing delivered checkpoint: {ckpt_path}"
    ckpt_sha = sha256_file(ckpt_path)
    assert ckpt_sha == hashes["act_plus_v2_hold960_50k_seed33"]["sha256"], (
        f"Checkpoint SHA mismatch: {ckpt_sha} vs {hashes['act_plus_v2_hold960_50k_seed33']['sha256']}"
    )
    audit["checkpoint_verified"] = True
    audit["checkpoint_sha256"] = ckpt_sha

    # 2. Verify all 2D frozen traces
    d2_dir = ROOT / "evidence" / "2d"
    for folder in sorted(d2_dir.iterdir()):
        if not folder.is_dir():
            continue
        gz = folder / "traces.jsonl.gz"
        if gz.is_file():
            audit["2d"][folder.name] = verify_trace_file(gz, folder / "summary.json", seeds_2d)

    # 3. Verify all Panda frozen traces
    panda_dir = ROOT / "evidence" / "panda"
    for gz in sorted(panda_dir.glob("*.jsonl.gz")):
        base_name = gz.name.removesuffix(".jsonl.gz")
        if base_name.endswith("_traces"):
            base_name = base_name.removesuffix("_traces")
        audit["panda"][base_name] = verify_trace_file(gz, panda_dir / f"{base_name}.json", seeds_panda)

    # 4. Verify figures & showcase videos
    for png in sorted((ROOT / "figures").glob("*.png")):
        assert png.stat().st_size > 1024, f"Empty/corrupt figure: {png}"
        audit["figures"][png.name] = {"bytes": png.stat().st_size, "sha256": sha256_file(png)}

    for mp4 in sorted((ROOT / "videos").glob("*.mp4")):
        assert mp4.stat().st_size > 50_000, f"Empty/corrupt video: {mp4}"
        audit["videos"][mp4.name] = {"bytes": mp4.stat().st_size, "sha256": sha256_file(mp4)}

    assert len(audit["2d"]) >= 7, f"Expected >=7 2D suites, got {len(audit['2d'])}"
    assert len(audit["panda"]) >= 9, f"Expected >=9 Panda suites, got {len(audit['panda'])}"
    assert len(audit["figures"]) == 5, f"Expected 5 figures, got {len(audit['figures'])}"
    assert len(audit["videos"]) == 7, f"Expected 7 showcase videos, got {len(audit['videos'])}"

    audit_path = ROOT / "evidence" / "audit_report.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # 5. Build complete delivery manifest.json (every file except manifest.json itself)
    manifest_files = []
    total_bytes = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.name == "manifest.json":
            continue
        if "__pycache__" in p.parts:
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
        "primary_model": "ACT++ v2 (Hold@96.0% + FineTail, seed 33 @ 50k)",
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
        "panda_suites": sorted(audit["panda"].keys()),
        "figures": len(audit["figures"]),
        "videos": len(audit["videos"]),
        "manifest_files": manifest["file_count"],
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }, indent=2))


if __name__ == "__main__":
    main()
