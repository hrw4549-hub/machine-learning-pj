"""Safely extract the user's handoff archives without executing their scripts."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA_SHA = "0924de350abc138d9b49be221512aa3f8eba8278acb46eee3311cc8d22549270"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def safe_extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for info in handle.infolist():
            relative = PurePosixPath(info.filename.replace("\\", "/"))
            target = (root / str(relative)).resolve()
            if relative.is_absolute() or ".." in relative.parts or root not in target.parents or ":" in info.filename:
                raise ValueError(f"Unsafe archive path: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Symlink archive member: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif target.exists():
                # Retain the supplied standalone README over the original empty entry.
                if info.file_size == 0 and target.name == "DATA_README.md":
                    continue
                if target.read_bytes() != handle.read(info):
                    raise FileExistsError(f"Conflicting existing input: {target}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with handle.open(info) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-zip", required=True, type=Path)
    parser.add_argument("--data-readme", type=Path)
    parser.add_argument("--environment-zip", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    safe_extract(args.data_zip, args.root / "inputs/lift_data")
    if args.environment_zip:
        safe_extract(args.environment_zip, args.root / "inputs/environment")
    if args.data_readme:
        target = args.root / "inputs/lift_data/DATA_README.md"
        if target.exists() and target.stat().st_size and target.read_bytes() != args.data_readme.read_bytes():
            raise FileExistsError("Existing nonempty DATA_README differs")
        shutil.copy2(args.data_readme, target)
    dataset = args.root / "inputs/lift_data/data/processed/lift_ph_image128_90demos.hdf5"
    actual = digest(dataset)
    if actual != DATA_SHA:
        raise ValueError(f"Dataset SHA256 differs from frozen handoff: {actual}")
    print(json.dumps({"dataset": str(dataset), "sha256": actual, "verified": True}, indent=2))


if __name__ == "__main__":
    main()
