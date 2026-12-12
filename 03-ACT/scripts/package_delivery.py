"""Package the exact runnable source, inputs, and measured formal experiments."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def selected_files():
    paths = [ROOT / name for name in ["README.md", "PLAN.md", ".gitignore", "requirements-train.txt", "requirements-eval.txt"]]
    for directory in ["src", "scripts", "configs", "tests", "docs", "vendor/act", "inputs",
                      "runs/lift20_seed42", "runs/lift50_seed42", "runs/lift20_test", "runs/lift50_test",
                      "runs/lift20_valid_dev_fixed", "runs/expert_replay_demo0", "runs/figures"]:
        paths.extend(p for p in (ROOT / directory).rglob("*") if p.is_file()
                     and ".git" not in p.parts and "__pycache__" not in p.parts)
    paths.extend(ROOT / "runs" / name for name in ["experiment_table.csv", "resume_verification.json", "unit_tests.log",
                   "lift20_console.log", "lift50_console.log", "lift20_test_console.log", "lift50_test_console.log",
                   "resume_full_console.log", "resume_split_console.log", "resume_continue_console.log"])
    return sorted(set(paths))


def main():
    output = ROOT / "delivery"
    output.mkdir(exist_ok=True)
    archive = output / "PJ7_Task3_Complete.zip"
    if archive.exists():
        raise FileExistsError(archive)
    paths = selected_files()
    manifest = {"root": "pj7_task3", "files": [{"path": str(p.relative_to(ROOT)).replace("\\", "/"),
                                                "bytes": p.stat().st_size, "sha256": digest(p)} for p in paths],
                "excluded": ["virtual environments", "download caches", "git internals", "disposable smoke/resume checkpoints"],
                "includes": ["formal best/last checkpoints", "original handoff data", "40 test videos", "source and licenses"]}
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as handle:
        for path in paths:
            handle.write(path, "pj7_task3/" + path.relative_to(ROOT).as_posix())
        handle.write(manifest_path, "pj7_task3/delivery/manifest.json")
    with zipfile.ZipFile(archive) as handle:
        bad = handle.testzip()
        if bad:
            raise RuntimeError(f"Archive CRC failed: {bad}")
    checksum = digest(archive)
    (output / "PJ7_Task3_Complete.zip.sha256").write_text(f"{checksum}  {archive.name}\n", encoding="ascii")
    result = {"archive": str(archive), "bytes": archive.stat().st_size, "files": len(paths),
              "sha256": checksum, "crc_verified": True}
    (output / "receipt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
