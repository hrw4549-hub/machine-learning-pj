"""Apply the documented robosuite 1.5.1 Windows DLL / GL fixes, idempotently.

Reference: https://github.com/ARISE-Initiative/robosuite/blob/master/docs/installation.md
Only modifies robosuite in the currently active virtual environment.
"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys


def main():
    if os.name != "nt":
        print("Windows compatibility fix not needed on this platform")
        return
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Activate a project venv before applying compatibility fixes")
    dist = importlib.metadata.distribution("robosuite")
    if dist.version != "1.5.1":
        raise RuntimeError("This guarded fix is specifically for robosuite==1.5.1")
    target = Path(dist.locate_file("robosuite/utils/binding_utils.py")).resolve()
    if Path(sys.prefix).resolve() not in target.parents:
        raise RuntimeError("Refusing to modify a package outside the active venv")
    mujoco_dist = importlib.metadata.distribution("mujoco")
    dll = Path(mujoco_dist.locate_file("mujoco/mujoco.dll"))
    copied = target.parent / "mujoco.dll"
    shutil.copy2(dll, copied)
    original = target.read_text(encoding="utf-8")
    before = '    else:\n        os.environ["MUJOCO_GL"] = "egl"'
    after = '    elif _SYSTEM == "Windows":\n        os.environ["MUJOCO_GL"] = "wgl"\n    else:\n        os.environ["MUJOCO_GL"] = "egl"'
    if 'elif _SYSTEM == "Windows":\n        os.environ["MUJOCO_GL"] = "wgl"' not in original:
        if original.count(before) != 1:
            raise RuntimeError("Unexpected binding_utils source; inspect manually")
        backup = target.with_suffix(".py.pj7-original")
        if not backup.exists():
            shutil.copy2(target, backup)
        target.write_text(original.replace(before, after), encoding="utf-8")
    print(json.dumps({"patched": str(target), "dll_sha256": hashlib.sha256(copied.read_bytes()).hexdigest(),
                      "binding_sha256": hashlib.sha256(target.read_bytes()).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
