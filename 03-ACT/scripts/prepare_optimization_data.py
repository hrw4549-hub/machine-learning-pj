"""Freeze v2 splits; optionally render only 50 additional training episodes.

No arguments (or --prepare-splits) prepares immutable manifests and TXT lists.
--render-extra copies old train50 + valid20 and renders extra50 to a NEW HDF5.
Neither old_test20 nor new_test60 is included in the training-image HDF5.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "inputs/lift_data/data/raw/low_dim_v15.hdf5"
OLD = ROOT / "inputs/lift_data/data/processed/lift_ph_image128_90demos.hdf5"
OLD_SPLITS = ROOT / "inputs/lift_data/splits"
OUTPUT = ROOT / "optimization/data"
SPLITS = OUTPUT / "splits"
MANIFEST = SPLITS / "manifest.json"
DESTINATION = OUTPUT / "lift_image128_train100.hdf5"
SALT = "PJ7-v2-20261108"
CAMERAS = ["agentview", "robot0_eye_in_hand"]
RAW_SHA = "2067777cb8b532e9263dd09fd6448c41cc31224bb27be4a3b734010ae13eb540"
OLD_SHA = "0924de350abc138d9b49be221512aa3f8eba8278acb46eee3311cc8d22549270"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def numeric_sort(ids):
    return sorted(ids, key=lambda value: int(value.split("_")[1]))


def decode(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


def read_ids(path):
    ids = Path(path).read_text(encoding="utf-8-sig").split()
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"Empty/duplicate split: {path}")
    return ids


def freeze_text(path, content):
    """Create once; an existing manifest/list is checked and never rewritten."""
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Frozen file differs; refusing to overwrite: {path}")
        return
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        if temporary.read_text(encoding="utf-8") != content:
            raise ValueError(f"Unexpected interrupted manifest: {temporary}")
    else:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    if path.exists():
        raise FileExistsError(path)
    os.replace(temporary, path)


def prepare_splits():
    if sha256(RAW) != RAW_SHA or sha256(OLD) != OLD_SHA:
        raise ValueError("Original data fingerprint differs from the audited handoff")
    original = {key: read_ids(OLD_SPLITS / (key + ".txt"))
                for key in ("train_20", "train_50", "valid", "test")}
    train50, valid, old_test = map(set, (original["train_50"], original["valid"], original["test"]))
    if [len(original[key]) for key in original] != [20, 50, 20, 20]:
        raise ValueError("Unexpected original split counts")
    if not set(original["train_20"]) <= train50 or train50 & valid or train50 & old_test or valid & old_test:
        raise ValueError("Original split leakage")
    with h5py.File(RAW, "r") as raw, h5py.File(OLD, "r") as old:
        all_ids = set(raw["data"])
        unused = all_ids - train50 - valid - old_test
        if len(all_ids) != 200 or len(unused) != 110 or unused & set(old["data"]):
            raise ValueError("Expected exactly 110 previously unrendered episodes")
        ranked = sorted(unused, key=lambda item: hashlib.sha256((SALT + "|" + item).encode("utf-8")).hexdigest())
        new_test, extra = numeric_sort(ranked[:60]), numeric_sort(ranked[60:])
        splits = {"train_20": original["train_20"], "train_50": original["train_50"],
                  "train_100": numeric_sort(train50 | set(extra)), "valid": original["valid"],
                  "test": new_test, "old_test": original["test"]}
        # Only names, shapes, dtypes and attribute presence are inspected here.
        for name in unused:
            demo = raw["data"][name]
            n = demo["actions"].shape[0]
            expected = {"actions": (n, 7), "states": (n, 32),
                        "obs/robot0_joint_pos": (n, 7), "obs/robot0_gripper_qpos": (n, 2)}
            if n < 1 or any(demo[key].shape != shape for key, shape in expected.items()) or "model_file" not in demo.attrs:
                raise ValueError(f"Missing rendering fields or inconsistent shapes: {name}")
        manifest = {
            "format_version": 2, "salt": SALT,
            "assignment": "Sort unused IDs by sha256(UTF8(salt + '|' + demo_id)); first 60 = test, remaining 50 = extra_train; output lists numerically sorted except preserved original lists.",
            "source_raw": str(RAW.relative_to(ROOT)).replace("\\", "/"), "source_raw_sha256": RAW_SHA,
            "source_images": str(OLD.relative_to(ROOT)).replace("\\", "/"), "source_images_sha256": OLD_SHA,
            "original_split_sha256": {key: sha256(OLD_SPLITS / (key + ".txt")) for key in original},
            "splits": splits, "extra_train": extra,
            "statistics": {key: {"episodes": len(ids), "steps_from_shapes": sum(raw["data"][name]["actions"].shape[0] for name in ids)} for key, ids in splits.items()},
            "image_dataset_ids": numeric_sort(set(splits["train_100"]) | valid),
            "test_use": "New test60 is held out from fitting, statistics, model selection and training-image rendering. Use original raw model_file/states[0] only for final closed-loop evaluation.",
        }
    sets = [set(splits[key]) for key in ("train_100", "valid", "test", "old_test")]
    if any(a & b for i, a in enumerate(sets) for b in sets[i + 1:]) or set.union(*sets) != all_ids:
        raise ValueError("New partition is not a disjoint cover of all 200 episodes")
    SPLITS.mkdir(parents=True, exist_ok=True)
    freeze_text(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    for key, ids in splits.items():
        freeze_text(SPLITS / (key + ".txt"), "\n".join(ids) + "\n")
    print(json.dumps({"prepared_splits": True, "manifest": str(MANIFEST),
                      "manifest_sha256": sha256(MANIFEST), "statistics": manifest["statistics"]}), flush=True)
    return manifest


class RenderTimeLimit(Exception):
    pass


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise RenderTimeLimit("Cooperative deadline reached; partial HDF5 retained for episode-level resume")


def validate_demo(group):
    n = group["actions"].shape[0]
    if group["actions"].shape != (n, 7) or group["states"].shape != (n, 32):
        raise ValueError(f"Invalid numeric schema: {group.name}")
    for key, width in (("robot0_joint_pos", 7), ("robot0_gripper_qpos", 2)):
        if group["obs"][key].shape != (n, width):
            raise ValueError(f"Invalid observation schema: {group.name}/{key}")
    for camera in CAMERAS:
        image = group["obs"][camera + "_image"]
        if image.shape != (n, 128, 128, 3) or image.dtype != np.uint8:
            raise ValueError(f"Invalid image schema: {group.name}/{camera}")
    return n


def validate_file(handle, manifest, manifest_hash, require_complete):
    if decode(handle.attrs.get("manifest_sha256", "")) != manifest_hash:
        raise ValueError("Existing image file belongs to another manifest")
    if require_complete:
        if not handle.attrs.get("complete", False) or set(handle["data"]) != set(manifest["image_dataset_ids"]):
            raise ValueError("Image file is not complete")
        for name in manifest["image_dataset_ids"]:
            if not handle["data"][name].attrs.get("optimization_episode_complete", False):
                raise ValueError(f"Incomplete episode: {name}")
            validate_demo(handle["data"][name])
        for key in ("train_20", "train_50", "train_100", "valid"):
            if [decode(x) for x in handle["mask"][key][:]] != manifest["splits"][key]:
                raise ValueError(f"Incorrect completed mask: {key}")


def render_worker(manifest, args):
    deadline = time.monotonic() + max(0, args.max_wall_seconds - 60)
    manifest_hash = sha256(MANIFEST)
    if DESTINATION.exists():
        with h5py.File(DESTINATION, "r") as completed:
            validate_file(completed, manifest, manifest_hash, True)
        print(json.dumps({"already_complete": str(DESTINATION), "sha256": sha256(DESTINATION)}), flush=True)
        return 0
    partial = DESTINATION.with_suffix(".hdf5.partial")
    if shutil.disk_usage(OUTPUT).free < args.min_free_gib * 1024 ** 3:
        raise RuntimeError("Disk free space below configured reserve; no automatic deletion")
    os.environ["MUJOCO_GL"] = args.gl
    import robosuite as suite
    if suite.__version__ != "1.5.1" or importlib.metadata.version("mujoco") != "3.2.7":
        raise RuntimeError("Rendering is pinned to robosuite 1.5.1 and MuJoCo 3.2.7")
    np.random.seed(42)
    env = None
    try:
        with h5py.File(RAW, "r") as raw, h5py.File(OLD, "r") as old, h5py.File(partial, "a") as dst:
            if "data" not in dst:
                if len(dst) or len(dst.attrs):
                    raise ValueError("Unrecognized partial HDF5; refusing to overwrite")
                data = dst.create_group("data")
                for key, value in old["data"].attrs.items():
                    data.attrs[key] = value
                dst.attrs["manifest_sha256"] = manifest_hash
                dst.attrs["split_manifest"] = json.dumps(manifest)
                dst.attrs["source_sha256"] = RAW_SHA
                dst.attrs["source_image_sha256"] = OLD_SHA
                dst.attrs["complete"] = False
                dst.attrs["image_convention"] = "RGB uint8 THWC; vertically flipped from sim.render; no further flip in training."
                dst.attrs["generation_method"] = "Copy old train50+valid20; render extra_train50 stored states; no action playback. No test images included."
                dst.attrs["next_obs_note"] = "Low-dimensional next_obs only; no next_obs images."
                dst.attrs["render_packages"] = json.dumps({p: importlib.metadata.version(p) for p in ("mujoco", "robosuite", "numpy", "h5py")})
                dst.flush()
            validate_file(dst, manifest, manifest_hash, False)
            data = dst["data"]
            if set(data) - set(manifest["image_dataset_ids"]):
                raise ValueError("Partial file contains unexpected episodes")
            metadata = json.loads(decode(old["data"].attrs["env_args"]))
            kwargs = dict(metadata["env_kwargs"])
            kwargs.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
                          camera_names=CAMERAS, camera_heights=128, camera_widths=128, camera_depths=False)
            for name in manifest["image_dataset_ids"]:
                check_deadline(deadline)
                if name in data and data[name].attrs.get("optimization_episode_complete", False):
                    validate_demo(data[name])
                    continue
                if name in data:
                    # Only this script's unfinished group in its own partial file.
                    del data[name]
                    dst.flush()
                if name in old["data"]:
                    old.copy(old["data"][name], data, name=name)
                else:
                    if name not in manifest["extra_train"]:
                        raise ValueError("Refusing to render an episode outside extra_train")
                    if env is None:
                        env = suite.make(env_name=metadata["env_name"], **kwargs)
                    source = raw["data"][name]
                    raw.copy(source, data, name=name)
                    ep_meta = source.attrs.get("ep_meta")
                    env.set_ep_meta(json.loads(decode(ep_meta)) if ep_meta is not None else {})
                    env.reset()
                    env.reset_from_xml_string(env.edit_model_xml(decode(source.attrs["model_file"])))
                    env.sim.reset()
                    for key in ("robot0_joint_pos", "robot0_gripper_qpos"):
                        if key in env.observation_names:
                            env.modify_observable(observable_name=key, attribute="active", modifier=True)
                    n = source["states"].shape[0]
                    images = {camera: data[name]["obs"].create_dataset(camera + "_image",
                              shape=(n, 128, 128, 3), dtype=np.uint8, chunks=(1, 128, 128, 3),
                              compression="gzip", compression_opts=4) for camera in CAMERAS}
                    maximum_error = 0.0
                    for t in range(n):
                        check_deadline(deadline)
                        env.sim.set_state_from_flattened(source["states"][t])
                        env.sim.forward()
                        if t in (0, n // 2, n - 1):
                            obs = env._get_observations(force_update=True)
                            for key in ("robot0_joint_pos", "robot0_gripper_qpos"):
                                error = float(np.max(np.abs(obs[key] - source["obs"][key][t])))
                                if not np.isfinite(error) or error > 1e-5:
                                    raise ValueError(f"State/observation mismatch: {name}/{t}/{key}: {error}")
                                maximum_error = max(maximum_error, error)
                        for camera in CAMERAS:
                            image = np.ascontiguousarray(env.sim.render(width=128, height=128, camera_name=camera)[::-1])
                            if image.shape != (128, 128, 3) or image.dtype != np.uint8 or image.std() <= 1:
                                raise ValueError(f"Invalid/blank rendered image: {name}/{t}/{camera}")
                            images[camera][t] = image
                    data[name].attrs["max_checked_proprio_error"] = maximum_error
                validate_demo(data[name])
                data[name].attrs["optimization_episode_complete"] = True
                dst.flush()
                print(json.dumps({"completed_episode": name, "completed_count": sum(bool(g.attrs.get("optimization_episode_complete", False)) for g in data.values()), "total": 120}), flush=True)
                if shutil.disk_usage(OUTPUT).free < args.min_free_gib * 1024 ** 3:
                    raise RuntimeError("Disk reserve reached; completed episodes retained in partial file")
            if "mask" in dst:
                del dst["mask"]
            masks = dst.create_group("mask")
            for key in ("train_20", "train_50", "train_100", "valid"):
                masks.create_dataset(key, data=np.asarray(manifest["splits"][key], dtype="S"))
            data.attrs["total"] = sum(group["actions"].shape[0] for group in data.values())
            dst.attrs["complete"] = True
            dst.flush()
            validate_file(dst, manifest, manifest_hash, True)
        if DESTINATION.exists():
            raise FileExistsError(DESTINATION)
        os.replace(partial, DESTINATION)
        print(json.dumps({"complete": True, "dataset": str(DESTINATION), "sha256": sha256(DESTINATION)}), flush=True)
        return 0
    except RenderTimeLimit as exc:
        print(json.dumps({"complete": False, "status": "walltime_stopped", "partial": str(partial), "reason": str(exc)}), flush=True)
        return 3
    finally:
        if env is not None:
            env.close()


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-splits", action="store_true", help="Default action: create once or verify frozen split files")
    parser.add_argument("--render-extra", action="store_true", help="Also produce the 120-episode train100+valid image dataset")
    parser.add_argument("--max-wall-seconds", type=int, default=43200, help="Hard process budget including setup; maximum 12h")
    parser.add_argument("--min-free-gib", type=float, default=5.0)
    parser.add_argument("--gl", choices=["glfw", "egl", "osmesa"], default="glfw" if os.name == "nt" else "egl")
    parser.add_argument("--_render-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.max_wall_seconds <= 43200 or not np.isfinite(args.min_free_gib) or args.min_free_gib < 0:
        parser.error("max-wall-seconds must be 1..43200 and min-free-gib >= 0")
    manifest = prepare_splits()
    if not args.render_extra:
        return 0
    if args._render_worker:
        return render_worker(manifest, args)
    remaining = args.max_wall_seconds - (time.monotonic() - started)
    if remaining <= 60:
        print(json.dumps({"complete": False, "status": "walltime_stopped", "reason": "Not enough time for safe rendering startup"}), flush=True)
        return 3
    command = [sys.executable, str(Path(__file__).resolve()), "--render-extra", "--_render-worker",
               "--max-wall-seconds", str(int(remaining)), "--min-free-gib", str(args.min_free_gib), "--gl", args.gl]
    child = subprocess.Popen(command, cwd=ROOT, stdout=sys.stdout, stderr=sys.stderr,
                             stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        return child.wait(timeout=max(0.01, args.max_wall_seconds - (time.monotonic() - started)))
    except subprocess.TimeoutExpired:
        child.kill()  # Exact child owned by this invocation, never all Python processes.
        child.wait()
        print(json.dumps({"complete": False, "status": "walltime_killed", "note": "Retry checks the partial HDF5; a corrupt file is rejected, never silently replaced."}), flush=True)
        return 3
    except KeyboardInterrupt:
        child.kill()
        child.wait()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
