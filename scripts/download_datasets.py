#!/usr/bin/env python3
"""Download and verify PJ7 datasets from GitHub Release v1.0-datasets into their matching directories."""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import shutil
import sys
import urllib.error
import urllib.request
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RELEASE_BASE = (
    "https://github.com/hrw4549-hub/machine-learning-pj/releases/download/v1.0-datasets"
)

ASSETS = [
    {
        "name": "low_dim_v15.hdf5",
        "group": "lift",
        "size_bytes": 21084088,
        "sha256": "2067777cb8b532e9263dd09fd6448c41cc31224bb27be4a3b734010ae13eb540",
        "dest_file": "02-Lift数据/data/raw/low_dim_v15.hdf5",
        "extract_dir": None,
        "marker_rel": None,
    },
    {
        "name": "lift_ph_image128_90demos.hdf5",
        "group": "lift",
        "size_bytes": 146335522,
        "sha256": "0924de350abc138d9b49be221512aa3f8eba8278acb46eee3311cc8d22549270",
        "dest_file": "02-Lift数据/data/processed/lift_ph_image128_90demos.hdf5",
        "extract_dir": None,
        "marker_rel": None,
    },
    {
        "name": "pusht.zip",
        "group": "pusht",
        "size_bytes": 30988725,
        "sha256": "63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9",
        "dest_file": "05-推T/data/pusht.zip",
        "extract_dir": "05-推T/data/raw",
        "marker_rel": "pusht/pusht_cchi_v7_replay.zarr/.zattrs",
    },
    {
        "name": "pusht_human_corrections.zip",
        "group": "pusht",
        "size_bytes": 981213,
        "sha256": "e65f239796c3895ec092f6541180c93a6d3c41af9f59455b8a27e39ad1027e93",
        "dest_file": None,
        "extract_dir": "05-推T/data",
        "marker_rel": "human_corrections",
    },
    {
        "name": "pusht_act_plus_caches.zip",
        "group": "pusht",
        "size_bytes": 5612852,
        "sha256": "765168e7ed65695357034312ece0b91645e287d37ffb3daa64bf9e2ca2bad116",
        "dest_file": None,
        "extract_dir": "05-推T/data/caches",
        "marker_rel": "panda_rs_800000_dataset.npz",
    },
    {
        "name": "routeA_dualview_hold960.zip",
        "group": "routeA",
        "size_bytes": 8468935,
        "sha256": "c6836e1a3037cc992a4b5e9e98dd274a546701df7cb9caaf0c71151cdecf975a",
        "dest_file": None,
        "extract_dir": "05-推T/routeA/data",
        "marker_rel": "dualview_hold960/meta.json",
    },
    {
        "name": "routeA_dagger_round1_300.zip",
        "group": "routeA",
        "size_bytes": 117561803,
        "sha256": "e484c86b0899a38ab0336642c869ecf6adaf6396d9b97bb2c1b924720eff703a",
        "dest_file": None,
        "extract_dir": "05-推T/routeA/data",
        "marker_rel": "dagger_round1_300/meta.json",
    },
    {
        "name": "routeA_dagger_round2_250.zip",
        "group": "routeA",
        "size_bytes": 141898208,
        "sha256": "d3716d2fe7e08d6b398d31c2858118803b71a187ce7aede26b4838d212dda3c6",
        "dest_file": None,
        "extract_dir": "05-推T/routeA/data",
        "marker_rel": "dagger_round2_250/meta.json",
    },
    {
        "name": "routeA_teacher_wrap_recovery_400.zip",
        "group": "routeA",
        "size_bytes": 425077773,
        "sha256": "3f0ca63eb91003f27683315ed9b806c074afadda45d46f1819b33a435982ebdb",
        "dest_file": None,
        "extract_dir": "05-推T/routeA/data",
        "marker_rel": "teacher_wrap_recovery_400/meta.json",
        "parts": [
            {"name": "routeA_teacher_wrap_recovery_400.zip.part01", "size_bytes": 104857600, "sha256": "c86388586111c5eea1fd6fb69e5edb17dfd5f9fe333337cbca79077bb982c696"},
            {"name": "routeA_teacher_wrap_recovery_400.zip.part02", "size_bytes": 104857600, "sha256": "efde8d498cf3f6706c4f719b4d55130321bca8f279a5cd000b33c27d72542eea"},
            {"name": "routeA_teacher_wrap_recovery_400.zip.part03", "size_bytes": 104857600, "sha256": "554d6874dbb0fa979b6eb7c4ece68af61002f1f2a383889f73cff89083c8ff02"},
            {"name": "routeA_teacher_wrap_recovery_400.zip.part04", "size_bytes": 104857600, "sha256": "01bd6c1407708b8e0528cdf53181d931eb893147b313658aaccc7c4a53a5d2e2"},
            {"name": "routeA_teacher_wrap_recovery_400.zip.part05", "size_bytes": 5647373, "sha256": "29b350f20d535a30cc088fae4bcf8c2649ca5c60bd999b4be07ed7c5c89aad77"},
        ],
    },
    {
        "name": "routeA_teacher_demos_800.zip",
        "group": "routeA",
        "size_bytes": 825861942,
        "sha256": "a55c0944598552d341f47d62500eb2afc4142f8c14a6812f95b1dfef21b6b940",
        "dest_file": None,
        "extract_dir": "05-推T/routeA/data",
        "marker_rel": "teacher_demos_800/meta.json",
        "parts": [
            {"name": "routeA_teacher_demos_800.zip.part01", "size_bytes": 104857600, "sha256": "e61d44d341d58458d5f9fa3bc2a1c09cfa142c8e08d84f1623ff644569b86728"},
            {"name": "routeA_teacher_demos_800.zip.part02", "size_bytes": 104857600, "sha256": "3262ab5804b08c6cf701046ae8e58b7812878fb1da8af5fed99dcd4a2e8d787a"},
            {"name": "routeA_teacher_demos_800.zip.part03", "size_bytes": 104857600, "sha256": "4a0ae1d8fafe840cd69b829be629b11dde3fbf4de7d3e14dce80433791f225e5"},
            {"name": "routeA_teacher_demos_800.zip.part04", "size_bytes": 104857600, "sha256": "adb96e498f28f158541d19dd30b5b50faa3b9def31995287806fc74334324f86"},
            {"name": "routeA_teacher_demos_800.zip.part05", "size_bytes": 104857600, "sha256": "21f1c49746e57ab3b9fb14576bfe7cceed83c4a9dd19cdf644db93f1efc6115b"},
            {"name": "routeA_teacher_demos_800.zip.part06", "size_bytes": 104857600, "sha256": "aeac188be1e47a183288c70c88e2e2bdf158c6e7a326478776f6340e3a186aa5"},
            {"name": "routeA_teacher_demos_800.zip.part07", "size_bytes": 104857600, "sha256": "41dd701c7a1ee46e3bf7748f0a0313286e199cf211aa762650efc3c082cd6b49"},
            {"name": "routeA_teacher_demos_800.zip.part08", "size_bytes": 91858742, "sha256": "ddb8da887ca1be606421194e3a0eb8eb14b621f5330172b5eb75839c0c9ce197"},
        ],
    },
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: pathlib.Path, expected_size: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    req = urllib.request.Request(url, headers={"User-Agent": "pj7-dataset-downloader/1.0"})
    downloaded = 0
    last_pct = -20
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or expected_size or 0)
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                if pct >= last_pct + 20:
                    last_pct = pct
                    print(
                        f"  ... {pct}% ({downloaded/1024/1024:.1f} / {total/1024/1024:.1f} MB)",
                        flush=True,
                    )
    tmp.replace(dst)


def ensure_verified_file(url: str, dst: pathlib.Path, expected_size: int, expected_sha: str) -> None:
    if dst.is_file() and sha256_file(dst) == expected_sha:
        print(f"[VERIFIED] Cached {dst.name} SHA-256 OK")
        return
    print(f"[DOWNLOAD] {dst.name} ({expected_size/1024/1024:.2f} MB) <- {url}")
    download_file(url, dst, expected_size)
    got = sha256_file(dst)
    if got != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {dst.name}: expected {expected_sha}, got {got}")
    print(f"[VERIFIED] {dst.name} SHA-256 OK")


def reassemble_parts(parts: list[dict], out_zip: pathlib.Path, cache_dir: pathlib.Path, keep_parts: bool) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    part_paths = []
    for part in parts:
        p_path = cache_dir / part["name"]
        ensure_verified_file(
            f"{RELEASE_BASE}/{part['name']}", p_path, part["size_bytes"], part["sha256"]
        )
        part_paths.append(p_path)

    tmp_out = out_zip.with_name(out_zip.name + ".merge")
    print(f"[MERGE] Combining {len(part_paths)} parts -> {out_zip.name}")
    with tmp_out.open("wb") as dst:
        for p_path in part_paths:
            with p_path.open("rb") as src:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
    tmp_out.replace(out_zip)

    if not keep_parts:
        for p_path in part_paths:
            if p_path.exists():
                p_path.unlink()


def safe_extract(zip_path: pathlib.Path, out_dir: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            target = (base / info.filename).resolve()
            if not str(target).startswith(str(base)):
                raise RuntimeError(f"Unsafe zip entry skipped: {info.filename}")
        zf.extractall(base)


def link_or_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)  # avoid duplicating the 146 MB dataset on disk
    except OSError:
        shutil.copy2(src, dst)


def sync_lift_inputs() -> None:
    """Make the Lift data and splits visible at the paths expected by 03-ACT/configs/lift_act.json."""
    act = REPO_ROOT / "03-ACT"
    inputs = act / "inputs" / "lift_data"
    splits = act / "splits"
    if splits.is_dir():
        for f in sorted(splits.iterdir()):
            if f.is_file():
                link_or_copy(f, inputs / "splits" / f.name)
    for rel in ("data/processed/lift_ph_image128_90demos.hdf5", "data/raw/low_dim_v15.hdf5"):
        src = REPO_ROOT / "02-Lift数据" / rel
        if src.is_file():
            link_or_copy(src, inputs / rel)
    print("[SYNC] Lift data and splits ready under 03-ACT/inputs/lift_data/")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and extract PJ7 datasets from GitHub Release v1.0-datasets."
    )
    parser.add_argument(
        "--group",
        choices=["lift", "pusht", "routeA", "all"],
        default="all",
        help="Dataset group to download (default: all).",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Download only specific asset filename(s), e.g. --only low_dim_v15.hdf5",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Keep downloaded .zip bundles without extracting.",
    )
    parser.add_argument(
        "--keep-zips",
        action="store_true",
        help="Do not delete temporary downloaded .zip/.part files after extraction.",
    )
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=REPO_ROOT / ".dataset_cache",
        help="Temporary download directory for zip archives.",
    )
    args = parser.parse_args()

    selected = []
    for item in ASSETS:
        if args.only:
            if item["name"] in args.only:
                selected.append(item)
        elif args.group == "all" or item["group"] == args.group:
            selected.append(item)

    if not selected:
        print("No matching assets selected.", file=sys.stderr)
        return 1

    for item in selected:
        name = item["name"]
        url = f"{RELEASE_BASE}/{name}"
        dest_file = REPO_ROOT / item["dest_file"] if item["dest_file"] else None
        extract_dir = REPO_ROOT / item["extract_dir"] if item["extract_dir"] else None

        if dest_file and dest_file.is_file() and sha256_file(dest_file) == item["sha256"]:
            print(f"[SKIP] {name} already verified at {item['dest_file']}")
            if extract_dir and not args.skip_extract:
                marker = extract_dir / item["marker_rel"]
                if not marker.exists():
                    print(f"[EXTRACT] {name} -> {item['extract_dir']}")
                    safe_extract(dest_file, extract_dir)
            continue

        if extract_dir and item["marker_rel"] and not args.skip_extract and not dest_file:
            if (extract_dir / item["marker_rel"]).exists():
                print(f"[SKIP] {name} extracted target already present ({item['marker_rel']})")
                continue

        dl_path = dest_file if dest_file else (args.cache_dir / name)
        try:
            if not (dl_path.is_file() and sha256_file(dl_path) == item["sha256"]):
                if "parts" in item:
                    reassemble_parts(item["parts"], dl_path, args.cache_dir, args.keep_zips)
                    got = sha256_file(dl_path)
                    if got != item["sha256"]:
                        raise RuntimeError(
                            f"Reassembled SHA-256 mismatch for {name}: expected {item['sha256']}, got {got}"
                        )
                    print(f"[VERIFIED] Reassembled {name} SHA-256 OK")
                else:
                    ensure_verified_file(url, dl_path, item["size_bytes"], item["sha256"])
        except urllib.error.URLError as exc:
            print(f"[ERROR] Failed to download {name}: {exc}", file=sys.stderr)
            return 2

        if extract_dir and not args.skip_extract:
            print(f"[EXTRACT] {name} -> {item['extract_dir']}")
            safe_extract(dl_path, extract_dir)
            if not dest_file and not args.keep_zips and dl_path.exists():
                dl_path.unlink()

    if args.cache_dir.exists() and not any(args.cache_dir.iterdir()):
        shutil.rmtree(args.cache_dir)

    if any(item["group"] == "lift" for item in selected):
        sync_lift_inputs()

    print("All requested datasets are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
