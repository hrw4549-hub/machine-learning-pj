"""PushT feasibility baseline using the existing, pinned PJ7 ACT architecture.

All outputs are separate from Lift. Run --help for prepare/train/evaluate/replay.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import argparse
from bisect import bisect_right
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import urllib.request
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

ROOT = Path(__file__).resolve().parent
LIFT = ROOT.parent / "Task3-合并交接" / "pj7_task3"
sys.path.insert(0, str(LIFT))
sys.path.insert(0, str(ROOT.parent))
from local_runtime import enable_compat
enable_compat()
from src.model import ACTModel
from src.policy import ACTPolicy
from src.train import losses, validate

URL = "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip"


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def open_data():
    import zarr
    manifest = json.loads((ROOT / "data/source.json").read_text(encoding="utf-8"))
    return zarr.open(str(ROOT / manifest["zarr_path"]), mode="r"), manifest


def prepare(args):
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    receipt = data / "source.json"
    if receipt.exists():
        z, manifest = open_data()
        if sha256(data / "pusht.zip") != manifest["archive_sha256"]:
            raise ValueError("Downloaded archive differs from the recorded source")
        print(json.dumps(manifest, indent=2))
        return
    archive = data / "pusht.zip"
    if not archive.exists():
        part = archive.with_suffix(".zip.part")
        print("Downloading the public Diffusion Policy PushT demonstrations...", flush=True)
        urllib.request.urlretrieve(URL, part)
        part.replace(archive)
    unpacked = data / "raw"
    unpacked.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        if sum(i.file_size for i in zf.infolist()) > 2_000_000_000:
            raise ValueError("Unexpectedly large archive")
        for entry in zf.infolist():
            dest = (unpacked / entry.filename).resolve()
            if unpacked.resolve() not in dest.parents or ((entry.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError("Unsafe archive entry")
        zf.extractall(unpacked)
    import zarr
    paths = list(unpacked.rglob("*.zarr"))
    if len(paths) != 1:
        raise ValueError(f"Expected one Zarr dataset, found {paths}")
    z = zarr.open(str(paths[0]), mode="r")
    ends = np.asarray(z["meta/episode_ends"][:], dtype=np.int64)
    n = int(ends[-1])
    if len(ends) < 90 or np.any(np.diff(np.r_[0, ends]) <= 0):
        raise ValueError("Invalid episode boundaries")
    for key, tail in (("img", (96, 96, 3)), ("state", (5,)), ("action", (2,))):
        if z[f"data/{key}"].shape != (n,) + tail:
            raise ValueError(f"Unexpected {key} schema: {z[f'data/{key}'].shape}")
    # The official Zarr stores integer-valued 0..255 RGB pixels as float32.
    # Audit every chunk before losslessly storing selected episodes as uint8 in RAM.
    for start in range(0, n, 256):
        rgb_uint8(z["data/img"][start:start+256])
    state, action = z["data/state"][:], z["data/action"][:]
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("Nonfinite data")
    # Same transition semantics as the upstream image dataset: obs[t] -> action[t: t+K].
    order = np.random.default_rng(42).permutation(len(ends)).tolist()
    pool, valid, test = order[:-40], order[-40:-20], order[-20:]
    splits = {"train_20": pool[:20], "train_50": pool[:50], "train_all": pool,
              "valid": valid, "test": test}
    manifest = {"source_url": URL, "archive_sha256": sha256(archive),
                "zarr_path": str(paths[0].relative_to(ROOT)), "episodes": len(ends), "transitions": n,
                "shapes": {k: list(z[f"data/{k}"].shape) for k in ("img", "state", "action")},
                "split_seed": 42, "splits": splits,
                "state_input": "state[:, :2] = pusher x,y (no privileged T pose)",
                "image_storage": "official float32 integer-valued RGB [0,255]; lossless uint8 conversion, then /255 for ACT",
                "action": "absolute pusher target x,y in [0,512], NOT Lift [-1,1] OSC commands",
                "timing": "RGB img[t], state[t,:2] predict action[t:t+K], no cross-episode chunks",
                "source_model_sha256": sha256(LIFT / "src/model.py")}
    write_json(receipt, manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def rgb_uint8(images):
    images = np.asarray(images)
    if not np.isfinite(images).all() or images.min() < 0 or images.max() > 255 or np.any(images != np.rint(images)):
        raise ValueError("Expected finite integer-valued RGB pixels in [0,255]")
    return images.astype(np.uint8, copy=False)


class PushTDataset:
    def __init__(self, z, ids, stats, chunk):
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Episode IDs must be nonempty and unique")
        ends = np.r_[0, z["meta/episode_ends"][:]].astype(int)
        self.chunk, self.episodes, self.offsets = chunk, [], [0]
        for ep in ids:
            sl = slice(ends[ep], ends[ep + 1])
            state = (z["data/state"][sl, :2].astype(np.float32) - stats["state_mean"]) / stats["state_std"]
            action = (z["data/action"][sl].astype(np.float32) - stats["action_mean"]) / stats["action_std"]
            self.episodes.append((state.astype(np.float32), action.astype(np.float32), rgb_uint8(z["data/img"][sl])))
            self.offsets.append(self.offsets[-1] + len(action))

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = bisect_right(self.offsets, index) - 1
        t = index - self.offsets[ep]
        state, action, images = self.episodes[ep]
        count = min(self.chunk, len(action) - t)
        targets = np.zeros((self.chunk, 2), dtype=np.float32)
        targets[:count] = action[t:t + count]
        return {"state": state[t].copy(), "images": images[t].transpose(2, 0, 1)[None].astype(np.float32) / 255.,
                "actions": targets, "is_pad": np.arange(self.chunk) >= count}


def fit_stats(z, ids):
    ends = np.r_[0, z["meta/episode_ends"][:]].astype(int)
    result = {"train_episode_ids": ids, "state_keys": ["agent_pos"]}
    for name, key, width in (("state", "state", 2), ("action", "action", 2)):
        values = np.concatenate([z[f"data/{key}"][ends[i]:ends[i+1], :width] for i in ids]).astype(np.float64)
        result[name + "_mean"] = values.mean(0).tolist()
        result[name + "_std"] = np.maximum(values.std(0), 0.01).tolist()
    return result


def config_for(args):
    return {"name": "pusht_act_small", "state_dim": 2, "action_dim": 2, "state_keys": ["agent_pos"],
            "camera_names": ["overhead"], "image_size": 96, "action_low": 0., "action_high": 512.,
            "hidden_dim": 128, "dim_feedforward": 512, "enc_layers": 2, "dec_layers": 2,
            "nheads": 4, "chunk_size": args.chunk_size, "backbone": "resnet18",
            "pretrained_backbone": not args.no_pretrained, "dropout": 0.1, "kl_weight": 10.,
            "lr": 1e-4, "lr_backbone": 1e-5, "weight_decay": 1e-4, "grad_clip": 1.,
            "batch_size": args.batch_size, "steps": args.steps, "eval_every": args.eval_every,
            "seed": args.seed, "amp": True, "amp_dtype": "bfloat16", "train_split": args.split}


def plot_training(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output)
    rows = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    keys = ["step", "train_loss", "train_l1", "train_kl", "val_prior_l1", "val_first_action_l1", "elapsed_seconds"]
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for ax, key, title in zip(axes, ["train_l1", "val_prior_l1", "val_first_action_l1"],
                              ["Train reconstruction L1", "Validation chunk L1 (z=0)", "Validation first action L1"]):
        points = [r for r in rows if key in r]
        ax.plot([r["step"] for r in points], [r[key] for r in points], marker="o", markersize=3, color="#136a97")
        ax.set(title=title, xlabel="Updates", ylabel="Normalized L1")
        ax.grid(alpha=.2)
    fig.savefig(output / "training_curves.png", dpi=160)
    plt.close(fig)


def train(args):
    if min(args.steps, args.eval_every, args.batch_size, args.chunk_size) < 1:
        raise ValueError("Positive training counts required")
    seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    z, manifest = open_data()
    # Rehash the source archive; never silently train against a different download.
    if sha256(ROOT / "data/pusht.zip") != manifest["archive_sha256"]:
        raise ValueError("Source fingerprint mismatch")
    ids, valid_ids, test_ids = [manifest["splits"][s] for s in (args.split, "valid", "test")]
    if set(ids) & (set(valid_ids) | set(test_ids)) or set(valid_ids) & set(test_ids):
        raise ValueError("Split leakage")
    config = config_for(args)
    stats = fit_stats(z, ids)
    train_data = PushTDataset(z, ids, stats, args.chunk_size)
    valid_data = PushTDataset(z, valid_ids, stats, args.chunk_size)
    output = Path(args.output).resolve()
    old = None
    if args.resume:
        resume = Path(args.resume).resolve()
        if resume != output / "last.pt":
            raise ValueError("Resume must use this run's last.pt")
        old = torch.load(resume, map_location="cpu", weights_only=False)
        for key, value in config.items():
            if key not in ("steps", "eval_every") and value != old["config"][key]:
                raise ValueError(f"Resume config changed: {key}")
        if old["source_sha256"] != manifest["archive_sha256"] or old["stats"] != stats:
            raise ValueError("Resume data/stats changed")
        if old["model_source_sha256"] != sha256(LIFT / "src/model.py"):
            raise ValueError("ACT model source changed")
        if old["local_compat_sha256"] != sha256(ROOT.parent / "local_runtime.py") or old["runner_sha256"] != sha256(__file__):
            raise ValueError("Training runner or local compatibility source changed")
        if args.steps <= old["step"]:
            raise ValueError("Resume target must exceed saved step")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory or --resume its last.pt")
    output.mkdir(parents=True, exist_ok=True)
    model = ACTModel(dict(config, pretrained_backbone=False if old else config["pretrained_backbone"])).to(device)
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]},
        {"params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad], "lr": config["lr_backbone"]}
    ], lr=config["lr"], weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(args.seed + 1)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    best, history, start = float("inf"), [], 0
    if old:
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        generator.set_state(old["sampler_rng"])
        torch.set_rng_state(old["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(old["cuda_rng"])
        random.setstate(old["python_rng"])
        np.random.set_state(old["numpy_rng"])
        best, history, start = old["best_val"], old["history"], old["step"]
    write_json(output / "config.json", config)
    write_json(output / "stats.json", stats)
    write_json(output / "data_manifest.json", manifest)
    versions = {n: importlib.metadata.version(n) for n in ["torch", "torchvision", "numpy", "gym-pusht", "pymunk", "zarr"]}
    write_json(output / "runtime.json", {"python": sys.version, "executable": sys.executable, "packages": versions,
        "device": str(device), "amp_effective": amp, "command": sys.argv,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "model_source_sha256": sha256(LIFT / "src/model.py"), "runner_sha256": sha256(__file__),
        "local_compat_sha256": sha256(ROOT.parent / "local_runtime.py")})
    with (output / "pip_freeze.txt").open("w", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f, check=True)
    begun = time.perf_counter()
    previous_seconds = old.get("elapsed_seconds", 0.) if old else 0.
    if not history:
        history.append({"step": 0, **validate(model, valid_data, args.batch_size, device)})
    totals, count = np.zeros(3), 0
    print(json.dumps({"train_episodes": len(ids), "valid_episodes": len(valid_ids), "train_frames": len(train_data), "config": config}), flush=True)
    for step in range(start + 1, args.steps + 1):
        model.train()
        indices = torch.randint(len(train_data), (args.batch_size,), generator=generator).tolist()
        batch = {k: v.to(device) for k, v in default_collate([train_data[i] for i in indices]).items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            loss, l1, kl = losses(model(batch["state"], batch["images"], batch["actions"], batch["is_pad"]), batch, config["kl_weight"])
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        totals += [loss.item(), l1.item(), kl.item()]
        count += 1
        if step % args.eval_every == 0 or step == args.steps:
            row = {"step": step, "train_loss": totals[0]/count, "train_l1": totals[1]/count,
                   "train_kl": totals[2]/count, **validate(model, valid_data, args.batch_size, device),
                   "elapsed_seconds": previous_seconds + time.perf_counter() - begun}
            history.append(row)
            improved = row["val_prior_l1"] < best
            best = min(best, row["val_prior_l1"])
            checkpoint = {"model": model.state_dict(), "config": config, "stats": stats, "step": step,
                          "source_sha256": manifest["archive_sha256"], "model_source_sha256": sha256(LIFT / "src/model.py"),
                          "local_compat_sha256": sha256(ROOT.parent / "local_runtime.py"), "runner_sha256": sha256(__file__)}
            if improved:
                torch.save(checkpoint, output / "best.pt.tmp")
                (output / "best.pt.tmp").replace(output / "best.pt")
            torch.save({**checkpoint, "optimizer": optimizer.state_dict(), "sampler_rng": generator.get_state(),
                        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                        "best_val": best, "history": history, "elapsed_seconds": row["elapsed_seconds"]}, output / "last.pt.tmp")
            (output / "last.pt.tmp").replace(output / "last.pt")
            write_json(output / "metrics.json", history)
            print(json.dumps(row), flush=True)
            totals, count = np.zeros(3), 0
    write_json(output / "summary.json", {"complete": True, "steps": args.steps, "best_val_prior_l1": best,
        "elapsed_seconds": previous_seconds + time.perf_counter() - begun,
        "note": "Offline action error is NOT a closed-loop success rate."})
    plot_training(output)


def new_env():
    import gym_pusht  # registers environment, but use the unwrapped instance for sustained success
    import gymnasium as gym
    return gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array",
                    observation_width=96, observation_height=96, visualization_width=384, visualization_height=384).unwrapped


def sustained_metrics(coverages, threshold, hold_steps):
    streak = longest = 0
    completion = None
    for step, coverage in enumerate(coverages, 1):
        streak = streak + 1 if coverage >= threshold else 0
        longest = max(longest, streak)
        if completion is None and streak >= hold_steps:
            completion = step
    return {"success": completion is not None, "completion_steps": completion,
            "max_consecutive_success_steps": longest, "max_coverage": max(coverages),
            "final_coverage": coverages[-1]}


def evaluate(args):
    if args.episodes < 1 or args.horizon < 1 or not 0 < args.threshold <= 1 or args.hold_seconds <= 0:
        raise ValueError("Invalid evaluation counts/threshold/hold duration")
    seed_all(42)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = new_env()
    policy = ACTPolicy(args.checkpoint, device=args.device, execution_horizon=args.execution_horizon)
    hz = env.metadata["render_fps"]
    hold = int(np.ceil(args.hold_seconds * hz))
    seeds = list(range(10000 if args.split == "valid" else 20000,
                       (10000 if args.split == "valid" else 20000) + args.episodes))
    protocol = {"checkpoint": str(Path(args.checkpoint).resolve()), "checkpoint_sha256": sha256(args.checkpoint),
                "split": args.split, "seeds": seeds, "horizon": args.horizon, "coverage_threshold": args.threshold,
                "hold_seconds": args.hold_seconds, "hold_steps": hold, "control_hz": hz,
                "execution_horizon": args.execution_horizon, "coverage_definition": "intersection(T,goal)/area(goal)",
                "termination": "Ignore the unwrapped environment's instantaneous-success flag; continue until sustained success or fixed horizon",
                "initial_states": [], "runner_sha256": sha256(__file__),
                "packages": {n: importlib.metadata.version(n) for n in ["gym-pusht", "pymunk", "gymnasium", "shapely", "torch"]}}
    write_json(output / "protocol.json", protocol)
    rows, writer = [], None
    begun = time.perf_counter()
    try:
        for index, seed in enumerate(seeds):
            obs, info = env.reset(seed=seed)
            policy.reset()
            protocol["initial_states"].append({"seed": seed, "agent_pos": info["pos_agent"].tolist(),
                                               "block_pose": info["block_pose"].tolist()})
            write_json(output / "protocol.json", protocol)
            if args.video:
                import cv2
                writer = cv2.VideoWriter(str(output / f"{seed}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), hz, (384, 384))
                if not writer.isOpened():
                    raise RuntimeError("Could not open video encoder")
                writer.write(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR))
            coverages, trace = [], []
            streak = 0
            for step in range(1, args.horizon + 1):
                action = policy.select_action({"agent_pos": obs["agent_pos"], "overhead_image": obs["pixels"]})
                obs, reward, terminated, truncated, info = env.step(action)
                # Reward saturates at 0.95; only raw geometric coverage measures overlap.
                coverage = float(info["coverage"])
                if not np.isfinite(coverage) or not np.isfinite(action).all():
                    raise FloatingPointError("Nonfinite simulation")
                coverages.append(coverage)
                streak = streak + 1 if coverage >= args.threshold else 0
                trace.append({"step": step, "coverage": coverage, "action": action.tolist(), "streak": streak})
                if writer:
                    writer.write(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR))
                if streak >= hold:
                    break
            row = {"seed": seed, "steps": len(trace), **sustained_metrics(coverages, args.threshold, hold)}
            row["status"] = "success" if row["success"] else "timeout"
            row["failure_category"] = None if row["success"] else (
                "threshold_reached_but_not_held" if row["max_coverage"] >= args.threshold else "threshold_never_reached")
            rows.append(row)
            write_json(output / f"trajectory_{seed}.json", trace)
            write_json(output / "episodes.json", rows)
            if writer:
                writer.release()
                writer = None
            print(json.dumps(row), flush=True)
    finally:
        if writer:
            writer.release()
        env.close()
        complete = len(rows) == len(seeds)
        success_steps = [r["completion_steps"] for r in rows if r["success"]]
        write_json(output / "summary.json", {"complete": complete, "episodes": len(rows), "planned_episodes": len(seeds),
            "successes": len(success_steps), "sustained_success_rate": len(success_steps)/len(rows) if complete else None,
            "timeouts": sum(not r["success"] for r in rows),
            "threshold_never_reached": sum(r["failure_category"] == "threshold_never_reached" for r in rows),
            "threshold_reached_but_not_held": sum(r["failure_category"] == "threshold_reached_but_not_held" for r in rows),
            "mean_max_coverage": float(np.mean([r["max_coverage"] for r in rows])) if rows else None,
            "mean_final_coverage": float(np.mean([r["final_coverage"] for r in rows])) if rows else None,
            "mean_completion_steps_success_only": float(np.mean(success_steps)) if success_steps else None,
            "elapsed_seconds": time.perf_counter()-begun,
            "note": "valid is for development; test must not be used for model/hyperparameter selection"})


def replay(args):
    """Check the dataset-to-simulator interface with recorded actions, not a learned policy."""
    import cv2
    z, manifest = open_data()
    ends = np.r_[0, z["meta/episode_ends"][:]].astype(int)
    ids = manifest["splits"]["valid"][:args.episodes]
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    env, rows = new_env(), []
    try:
        for ep in ids:
            first, end = ends[ep:ep+2]
            state = z["data/state"][first]
            env.reset(seed=42)
            # Stored states are actual world coordinates, NOT legacy reset arguments.
            # Setting angle first, then position, avoids legacy CoM-induced translation.
            env.agent.position = tuple(state[:2])
            env.agent.velocity = (0, 0)
            env.block.angle = float(state[4])
            env.block.position = tuple(state[2:4])
            env.block.velocity = (0, 0)
            env.block.angular_velocity = 0
            env.space.reindex_shapes_for_body(env.block)
            env.space.reindex_shapes_for_body(env.agent)
            obs = env.get_obs()
            recorded = rgb_uint8(z["data/img"][first])
            mae = float(np.abs(obs["pixels"].astype(float)-recorded.astype(float)).mean())
            cv2.imwrite(str(output / f"episode_{ep}_alignment.png"), cv2.cvtColor(np.concatenate([recorded, obs["pixels"]], axis=1), cv2.COLOR_RGB2BGR))
            coverages = []
            for action in z["data/action"][first:end]:
                _, _, _, _, info = env.step(action)
                coverages.append(float(info["coverage"]))
            final_recorded_state = z["data/state"][end-1]
            final_replayed_pose = np.array([*env.block.position, env.block.angle])
            env.block.angle = float(final_recorded_state[4])
            env.block.position = tuple(final_recorded_state[2:4])
            recorded_final_coverage = float(env._get_coverage())
            rows.append({"episode": ep, "first_image_pixel_mae_0_255": mae,
                         "max_coverage": max(coverages), "final_coverage": coverages[-1],
                         "recorded_last_state_coverage": recorded_final_coverage,
                         "replayed_final_block_pose": final_replayed_pose.tolist(),
                         "recorded_last_block_pose": final_recorded_state[2:5].tolist(),
                         "note": "Recorded last state precedes the last action; exact trajectory equality is not claimed"})
            print(json.dumps(rows[-1]), flush=True)
    finally:
        env.close()
    write_json(output / "replay.json", {"episodes": rows, "purpose": "expert-action replay, NOT ACT performance",
        "source_sha256": manifest["archive_sha256"], "runner_sha256": sha256(__file__)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").set_defaults(func=prepare)
    t = sub.add_parser("train")
    t.add_argument("--split", choices=["train_20", "train_50", "train_all"], default="train_50")
    t.add_argument("--output", required=True)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--eval-every", type=int, default=1000)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--chunk-size", type=int, default=20)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--device", default="cuda")
    t.add_argument("--resume")
    t.add_argument("--no-pretrained", action="store_true", help="Only for an explicitly separate smoke run")
    t.set_defaults(func=train)
    e = sub.add_parser("evaluate")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--output", required=True)
    e.add_argument("--split", choices=["valid", "test"], default="valid")
    e.add_argument("--episodes", type=int, default=20)
    e.add_argument("--horizon", type=int, default=300)
    e.add_argument("--threshold", type=float, default=0.95)
    e.add_argument("--hold-seconds", type=float, default=1.0)
    e.add_argument("--execution-horizon", type=int, default=1)
    e.add_argument("--device", default="cuda")
    e.add_argument("--video", action="store_true")
    e.set_defaults(func=evaluate)
    r = sub.add_parser("replay")
    r.add_argument("--episodes", type=int, default=3)
    r.add_argument("--output", required=True)
    r.set_defaults(func=replay)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
