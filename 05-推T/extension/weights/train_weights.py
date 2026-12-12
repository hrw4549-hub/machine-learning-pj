"""Fine-tune the ACT++ decoder on matched uniform and near-goal batches."""
from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import WEIGHT_PATH, WEIGHT_SHA, digest, load_act, write_json
from summarize import read_json

import cv2
import numpy as np
import torch

SEED = 931
BATCH = 20
HUMAN_FRACTION = .20
SAVES = (300, 900)
LR = 1e-5
WEIGHT_DECAY = 1e-4
EMA = .99
NEAR = (.85, .955)
MIN_MOVE = 4.0


def correction_indices(root, snapshot_path, episodes):
    accepted = root / "human_corrections" / "accepted"
    snapshot = {e["id"]: e for e in read_json(snapshot_path)["episodes"]}
    if len(snapshot) != 10 or set(snapshot) != {e.episode_id.removeprefix("human_") for e in episodes}:
        raise ValueError("Human episode inventory differs from the accepted snapshot")
    rows, indices = [], []
    offset = 0
    for ep in episodes:
        eid = ep.episode_id.removeprefix("human_")
        meta_path = accepted / f"{eid}.json"
        meta = read_json(meta_path)
        if digest(meta_path) != snapshot[eid]["metadata_sha256"] or len(ep.actions) != snapshot[eid]["human_steps"]:
            raise ValueError(f"Accepted snapshot mismatch for {eid}")
        with np.load(accepted / meta["npz_file"], allow_pickle=False) as data:
            mask = data["human"]
            # At t, the policy sees the state before env.step(t).
            pre = np.r_[np.nan, data["coverage_after"][:-1]][mask]
        move = np.linalg.norm(ep.actions - ep.state, axis=-1)
        eligible = np.flatnonzero((pre >= NEAR[0]) & (pre < NEAR[1]) & (move >= MIN_MOVE))
        indices.extend((offset + eligible).tolist())
        offset += len(ep.actions)
        rows.append({"episode": eid, "collection_seed": meta["scene_seed"],
                     "human_windows": len(ep.actions), "eligible": len(eligible),
                     "metadata_sha256": snapshot[eid]["metadata_sha256"], "npz_sha256": meta["npz_sha256"]})
    if not indices:
        raise ValueError("The near-goal sampler has no examples")
    return torch.tensor(indices, dtype=torch.long), rows


def train_arm(arm, root, weight, pub, human, eligible, manifest, device):
    from src.data import sample_fast_mixed_batch
    from src.models.act_plus import act_plus_loss

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED + 1)
    model = load_act(weight, device).model.eval().requires_grad_(False)
    # Keep frozen BN statistics and match the zero latent used during rollout.
    for module in (model.policy_decoder.layers[-1], model.decoder_norm, model.action_head):
        module.requires_grad_(True)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if list(trainable) != manifest["trainable_names"]:
        raise ValueError("Trainable parameters differ from the run manifest")
    ema = {name: p.detach().clone() for name, p in trainable.items()}
    initial = torch.load(weight, weights_only=True, map_location="cpu")
    norm, config, start_step = initial["normalization"], initial["config"], int(initial["step"])
    del initial
    if config["action_mode"] != "absolute":
        raise ValueError("This pilot trains absolute action targets")
    pos_mean, pos_std, act_mean, act_std = [
        torch.tensor(norm[key], dtype=torch.float32, device=device)
        for key in ("position_mean", "position_std", "action_mean", "action_std")]
    optimizer = torch.optim.AdamW(trainable.values(), lr=LR, weight_decay=WEIGHT_DECAY)
    human.high_cov_indices = eligible if arm == "targeted" else torch.arange(len(human), device=device)
    out = root / "checkpoints" / arm
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    log_path = root / f"{arm}.csv"
    with log_path.open("w", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(["update", "action_l1", "lr", "elapsed_s", "peak_gpu_mib"])
        for update in range(1, SAVES[-1] + 1):
            imgs, pos, _, actions, mask = sample_fast_mixed_batch(
                pub, human, BATCH, HUMAN_FRACTION, generator, device,
                state_noise_std=1.0, outline_aug_prob=.25, high_cov_human_prob=.50,
            )
            pos_norm = (pos - pos_mean) / pos_std
            target = (actions - act_mean) / act_std
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                output = model(imgs, pos_norm)
                loss = act_plus_loss(output, target, mask, kl_weight=0.0)["action_l1"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for name, value in ema.items():
                    value.lerp_(trainable[name], 1.0 - EMA)
            elapsed = round(time.perf_counter() - started, 3)
            writer.writerow([update, loss.item(), LR, elapsed, torch.cuda.max_memory_allocated() // (1024 ** 2)])
            if update == 1 or update % 100 == 0:
                log.flush()
                print(json.dumps({"arm": arm, "update": update, "loss": loss.item(), "seconds": elapsed}), flush=True)
            if update in SAVES:
                dest = out / f"step_{update:04d}.pt"
                state = {name: ema.get(name, tensor).detach().cpu() for name, tensor in model.state_dict().items()}
                temp = dest.with_suffix(".tmp")
                torch.save({"model": state, "normalization": norm, "config": config, "seed": SEED,
                            "step": start_step + update, "extension_arm": arm, "extension_updates": update,
                            "parent_sha256": WEIGHT_SHA}, temp)
                temp.replace(dest)
                write_json(dest.with_suffix(".json"), {"arm": arm, "update": update,
                           "checkpoint_sha256": digest(dest), "training_manifest_sha256": digest(root / "training.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--human-snapshot", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", choices=("uniform", "targeted"), nargs="+", default=["uniform", "targeted"])
    args = parser.parse_args()
    upstream, root = args.upstream.resolve(), args.root.resolve()
    weight = upstream / WEIGHT_PATH
    if digest(weight) != WEIGHT_SHA:
        raise ValueError("Source checkpoint fingerprint mismatch")
    sys.path.insert(0, str(upstream))
    from src.data import FastInRamDataset, load_pusht_bundle

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    device = torch.device("cuda")
    bundle = load_pusht_bundle(data_root=args.data_root, pred_horizon=16)
    eligible, human_rows = correction_indices(args.data_root, args.human_snapshot, bundle.human_train)
    zarr_path = args.data_root / read_json(args.data_root / "source.json")["zarr_path"].replace("\\", "/").removeprefix("data/")
    zarr_hashes = {p.relative_to(zarr_path).as_posix(): digest(p) for p in sorted(zarr_path.rglob("*")) if p.is_file()}
    if not zarr_hashes:
        raise ValueError('No public Zarr files available for fingerprinting')
    baseline = load_act(weight, device).model
    last_layer = len(baseline.policy_decoder.layers) - 1
    prefixes = (f"policy_decoder.layers.{last_layer}.", "decoder_norm.", "action_head.")
    trainable = {name: p.numel() for name, p in baseline.named_parameters() if name.startswith(prefixes)}
    del baseline
    manifest = {
        "seed": SEED, "batch": BATCH, "human_fraction": HUMAN_FRACTION, "targeted_human_fraction": .50,
        "target_pre_coverage": list(NEAR), "min_board_target_displacement": MIN_MOVE,
        "checkpoint_updates": list(SAVES), "optimizer": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY,
        "grad_clip": 1.0, "ema_decay": EMA, "precision": "bf16 autocast",
        "state_noise": 1.0, "outline_aug_prob": .25, "latent": "zero",
        "trainable_names": list(trainable), "trainable_params": sum(trainable.values()),
        "initialization_sha256": WEIGHT_SHA, "normalization": "from original checkpoint",
        "source_json_sha256": digest(args.data_root / "source.json"),
        "human_snapshot_sha256": digest(args.human_snapshot),
        "public_zarr_file_sha256": zarr_hashes, "dataset": bundle.manifest_summary,
        "human_episodes": human_rows, "eligible_human_windows": len(eligible),
        "source_sha256": {p.name: digest(p) for p in (
            Path(__file__), Path(load_act.__code__.co_filename), upstream / "src/data.py",
            upstream / "src/models/act_plus.py")},
        "gpu": torch.cuda.get_device_name(),
        "versions": {name: version(name) for name in ("torch", "torchvision", "numpy", "zarr", "numcodecs")},
    }
    root.mkdir(parents=True, exist_ok=True)
    path = root / "training.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError(f"Training identity differs at {path}; use a fresh output root")
    if not path.exists():
        write_json(path, manifest)
    print(json.dumps({"dataset": bundle.manifest_summary, "eligible": len(eligible),
                      "trainable": sum(trainable.values())}), flush=True)
    pub = FastInRamDataset(bundle.public_train, preload_device=device)
    human = FastInRamDataset(bundle.human_train, preload_device=device)
    del bundle
    eligible = eligible.to(device)
    for arm in args.arm:
        train_arm(arm, root, weight, pub, human, eligible, manifest, device)


if __name__ == "__main__":
    main()

