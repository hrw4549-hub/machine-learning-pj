"""Reference ACT data adapters, inference and paired closed-loop evaluation."""
from __future__ import annotations

from collections import deque
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REFERENCE_ROOT = ROOT.parent / "act-pusht-main"
DATASET_ROOT = REFERENCE_ROOT / "data/lerobot/pusht_image"
sys.path.insert(0, str(REFERENCE_ROOT / "src"))

from mini_wam.data import ActDataset, NormalizationStats
from mini_wam.data.dataset import IMAGENET_MEAN, IMAGENET_STD
from mini_wam.evaluation.act import _observation_tensors, load_act_checkpoint
from mini_wam.training.artifacts import normalization_dict
from mini_wam.training.reproducibility import seed_everything
from correction_data import HumanCorrectionDataset, load_snapshot, sha256, write_json


MODEL_OPTIONS = {
    "pretrained": True, "d_model": 256, "nhead": 8,
    "num_encoder_layers": 4, "num_latent_layers": 4,
    "latent_dim": 32, "chunk_size": 16,
}
PROTOCOL = {
    "max_steps": 300, "execute_steps": 4, "control_hz": 10,
    "primary_coverage": 0.90, "strict_coverage": 0.95, "hold_steps": 10,
    "release_coverage": 0.87,
    "coverage_definition": "area(intersection(block, goal)) / area(goal)",
    "evaluation_length": "300 executed actions for every scene",
    "primary_success": "any 10 consecutive coverages >= 0.90",
    "strict_success": "any 10 consecutive coverages >= 0.95",
    "release_success": "any executed coverage strictly > 0.87",
}


def configure_runtime(seed):
    seed_everything(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def normalization_from_dict(values):
    return NormalizationStats(**{
        key: torch.tensor(value, dtype=torch.float32) if isinstance(value, list) else value
        for key, value in values.items()
    })


def open_public_data():
    import zarr
    manifest = json.loads((ROOT / "data/source.json").read_text(encoding="utf-8"))
    path = ROOT / manifest["zarr_path"].replace("\\", "/")
    if sha256(ROOT / "data/pusht.zip") != manifest["archive_sha256"]:
        raise ValueError("Public archive differs from the recorded source")
    return zarr.open(str(path), mode="r"), manifest


def fit_training_normalization(zarr_data, episode_ids, corrections):
    ends = np.r_[0, zarr_data["meta/episode_ends"][:]].astype(int)
    values = {}
    for name, key in (("position", "state"), ("action", "action")):
        # Public terminal rows have no within-episode next observation.
        records = [zarr_data[f"data/{key}"][ends[i]:ends[i + 1] - 1, :2]
                   for i in episode_ids]
        records.extend(e.state if name == "position" else e.actions for e in corrections)
        records = np.concatenate(records).astype(np.float64)
        values[f"{name}_mean"] = records.mean(axis=0).tolist()
        values[f"{name}_std"] = np.maximum(records.std(axis=0), 1e-6).tolist()
    values["std_floor"] = 1e-6
    return normalization_from_dict(values)


class ReferenceHumanDataset:
    """Adapt validated human samples to the reference ACT's input convention."""

    def __init__(self, corrections, normalization):
        values = normalization_dict(normalization)
        stats = {"state_mean": values["position_mean"], "state_std": values["position_std"],
                 "action_mean": values["action_mean"], "action_std": values["action_std"]}
        self.source = HumanCorrectionDataset(corrections, stats, 16)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        sample = self.source[index]
        image = torch.from_numpy(sample["images"][0])
        episode = int(np.searchsorted(self.source.offsets, index, side="right") - 1)
        return {
            "observation_image": (image - IMAGENET_MEAN) / IMAGENET_STD,
            "agent_position": torch.from_numpy(sample["state"]),
            "action_chunk": torch.from_numpy(sample["actions"]),
            "action_valid_mask": torch.from_numpy(~sample["is_pad"]),
            "episode_id": torch.tensor(-episode - 1, dtype=torch.int64),
            "start_step": torch.tensor(index - self.source.offsets[episode], dtype=torch.int64),
        }


def build_training_data(snapshot, image_cache=None):
    corrections = load_snapshot(snapshot)
    zarr_data, manifest = open_public_data()
    train_ids, valid_ids, test_ids = [manifest["splits"][key]
                                    for key in ("train_all", "valid", "test")]
    if [len(train_ids), len(valid_ids), len(test_ids)] != [166, 20, 20]:
        raise ValueError("Expected the existing 166/20/20 episode split")
    if (set(train_ids) & (set(valid_ids) | set(test_ids))) or set(valid_ids) & set(test_ids):
        raise ValueError("Episode splits overlap")
    normalization = fit_training_normalization(zarr_data, train_ids, corrections)
    public = ActDataset(DATASET_ROOT, train_ids, normalization, image_cache_path=image_cache)
    validation = ActDataset(DATASET_ROOT, valid_ids, normalization, image_cache_path=image_cache)
    human = ReferenceHumanDataset(corrections, normalization)
    ends = np.r_[0, zarr_data["meta/episode_ends"][:]].astype(int)
    metadata = public.source.meta.episodes
    if not np.array_equal(metadata["dataset_from_index"], ends[:-1]):
        raise ValueError("LeRobot and existing public episode starts differ")
    if not np.array_equal(metadata["dataset_to_index"], ends[1:]):
        raise ValueError("LeRobot and existing public episode ends differ")
    if not np.array_equal(public._states.numpy(), zarr_data["data/state"][:, :2]):
        raise ValueError("LeRobot and Zarr pusher coordinates differ")
    if not np.array_equal(public._actions.numpy(), zarr_data["data/action"][:]):
        raise ValueError("LeRobot and Zarr action alignment differs")
    image_indices = np.unique(np.linspace(0, int(ends[-1]) - 1, 128, dtype=int))
    for index in image_indices:
        actual = public.source[int(index)]["observation.image"].permute(1, 2, 0).numpy()
        expected = zarr_data["data/img"][int(index)]
        # LeRobot 0.6's image path may return float RGB in [0, 1] even
        # when return_uint8=True. Compare the original 8-bit values.
        if np.issubdtype(actual.dtype, np.floating) and 0 <= actual.min() <= actual.max() <= 1:
            scaled = actual * np.float32(255)
            if not np.allclose(scaled, np.rint(scaled), atol=2e-5, rtol=0):
                raise ValueError(f"LeRobot RGB is not representable as 8-bit at row {index}")
            actual = np.rint(scaled).astype(np.uint8)
        if not np.array_equal(actual, expected):
            raise ValueError(f"LeRobot/Zarr RGB mismatch at row {index}")
    parquet_shas = {path.relative_to(DATASET_ROOT).as_posix(): sha256(path)
                    for path in sorted(DATASET_ROOT.glob("data/**/*.parquet"))}
    cache_fingerprint = (json.loads((Path(image_cache) / "manifest.json").read_text())
                         if image_cache is not None else None)
    summary = {
        "public_training_episodes": len(train_ids), "public_training_windows": len(public),
        "human_episodes": len(corrections), "human_training_windows": len(human),
        "validation_episodes": len(valid_ids), "validation_windows": len(validation),
        "held_out_episodes": len(test_ids), "train_episode_ids": train_ids,
        "validation_episode_ids": valid_ids, "test_episode_ids": test_ids,
        "snapshot_sha256": sha256(snapshot), "public_archive_sha256": manifest["archive_sha256"],
        "public_parquet_sha256": parquet_shas, "normalized_image_cache": cache_fingerprint,
        "all_public_states_and_actions_match": True, "exact_rgb_rows_checked": image_indices.tolist(),
        "public_terminal_rows_excluded": True,
        "human_terminal_rule": "all recorded human pre-action rows are valid targets",
    }
    return public, human, validation, normalization, summary


def coverage_metrics(coverages, threshold, hold_steps):
    streak = longest = 0
    completion = None
    for step, coverage in enumerate(coverages, 1):
        streak = streak + 1 if coverage >= threshold else 0
        longest = max(longest, streak)
        if completion is None and streak >= hold_steps:
            completion = step
    return {
        "success": completion is not None, "completion_steps": completion,
        "longest_streak": longest, "final_streak": streak,
        "final_hold_success": streak >= hold_steps,
    }


class ReferencePolicy:
    def __init__(self, checkpoint, audit, device="cuda", execute_steps=4):
        self.device = torch.device(device)
        self.model, self.normalization, self.saved = load_act_checkpoint(
            checkpoint, audit, self.device)
        self.execute_steps = execute_steps
        if not 1 <= execute_steps <= self.model.chunk_size:
            raise ValueError("Execution horizon must fit the predicted chunk")
        self.reset()

    def reset(self):
        self.actions = deque()

    @torch.inference_mode()
    def select_action(self, observation):
        if not self.actions:
            image, position = _observation_tensors(observation, self.normalization, self.device)
            prediction = self.model(image, position)
            actions = self.normalization.denormalize_action(prediction.cpu())[0]
            self.actions.extend(actions.clamp(0, 512).numpy()[:self.execute_steps])
        return np.asarray(self.actions.popleft(), dtype=np.float32)


def evaluate_policy(policy, seeds, output, *, checkpoint_hash, save_video_seeds=()):
    """Evaluate both hold thresholds on the same full 300-step trajectories."""
    import gymnasium as gym
    import gym_pusht
    import imageio.v2 as imageio

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    specification = {"seeds": list(seeds), "checkpoint_sha256": checkpoint_hash,
                     "protocol": PROTOCOL,
                     "packages": {name: importlib.metadata.version(name) for name in
                                  ("torch", "torchvision", "gym-pusht", "gymnasium", "pymunk", "shapely")}}
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != specification:
        raise ValueError("Existing evaluation belongs to a different checkpoint or protocol")
    write_json(protocol_path, specification)
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array",
                   observation_width=96, observation_height=96,
                   visualization_width=384, visualization_height=384).unwrapped
    rows = []
    started = time.perf_counter()
    was_training = policy.model.training
    policy.model.eval()
    try:
        for seed in seeds:
            target = output / f"episode_{seed}.json"
            video_path = output / f"scene_{seed}.mp4"
            if target.exists() and (seed not in save_video_seeds or video_path.exists()):
                rows.append(json.loads(target.read_text()))
                continue
            observation, info = env.reset(seed=seed)
            initial = {"agent_pos": np.asarray(info["pos_agent"]).tolist(),
                       "block_pose": np.asarray(info["block_pose"]).tolist()}
            policy.reset()
            trace = []
            writer = None
            try:
                if seed in save_video_seeds:
                    writer = imageio.get_writer(video_path, fps=10, codec="libx264",
                                                pixelformat="yuv420p", macro_block_size=16)
                    writer.append_data(env.render())
                for step in range(1, PROTOCOL["max_steps"] + 1):
                    # The legacy policy consumes the additional overhead_image key.
                    policy_observation = {**observation, "overhead_image": observation["pixels"]}
                    action = policy.select_action(policy_observation)
                    observation, _, _, _, info = env.step(action)
                    coverage = float(info["coverage"])
                    if not np.isfinite(action).all() or not np.isfinite(coverage):
                        raise FloatingPointError("Non-finite evaluation action or coverage")
                    trace.append({"step": step, "action": action.tolist(), "coverage": coverage})
                    if writer:
                        writer.append_data(env.render())
            finally:
                if writer:
                    writer.close()
            coverages = [item["coverage"] for item in trace]
            row = {
                "seed": seed, "initial_state": initial, "steps": len(trace),
                "hold90": coverage_metrics(coverages, .90, 10),
                "hold95": coverage_metrics(coverages, .95, 10),
                "ever_gt87": max(coverages) > .87,
                "max_coverage": max(coverages), "final_coverage": coverages[-1],
                "trace": trace, "video": video_path.name if writer else None,
            }
            write_json(target, row)
            rows.append(row)
            print(json.dumps({"seed": seed, "hold90": row["hold90"]["success"],
                              "hold95": row["hold95"]["success"],
                              "max_coverage": row["max_coverage"]}), flush=True)
    finally:
        env.close()
        policy.model.train(was_training)
    count = len(rows)
    summary = {
        "complete": count == len(seeds), "episodes": count,
        "hold90_successes": sum(r["hold90"]["success"] for r in rows),
        "hold95_successes": sum(r["hold95"]["success"] for r in rows),
        "ever_gt87_successes": sum(r["ever_gt87"] for r in rows),
        "final_hold90_successes": sum(r["hold90"]["final_hold_success"] for r in rows),
        "final_hold95_successes": sum(r["hold95"]["final_hold_success"] for r in rows),
        "mean_max_coverage": float(np.mean([r["max_coverage"] for r in rows])),
        "mean_final_coverage": float(np.mean([r["final_coverage"] for r in rows])),
        "mean_completion_steps_90": float(np.mean([r["hold90"]["completion_steps"] for r in rows
                                                    if r["hold90"]["success"]]))
                                    if any(r["hold90"]["success"] for r in rows) else None,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(output / "summary.json", summary)
    return summary
