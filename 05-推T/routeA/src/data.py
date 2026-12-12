"""Unified in-RAM Push-T dataset and Sim-to-Sim domain randomization."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

SCHEMA_HUMAN = "pusht_human_correction_v1"
COLLECTION_SEED_MIN, COLLECTION_SEED_MAX = 300000, 399999
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def default_baseline_data_root() -> Path:
    local = Path(__file__).resolve().parents[2] / "data"
    if local.is_dir():
        return local
    return Path(__file__).resolve().parents[2] / "PJ7_Task5" / "data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class EpisodeData:
    episode_id: str
    images: np.ndarray  # (L, 96, 96, 3) uint8
    state: np.ndarray   # (L, 2) float32 in [0, 512]
    actions: np.ndarray  # (L, 2) float32 in [0, 512]
    source: str         # "public_train", "public_valid", "public_test", "human"
    coverages: Optional[np.ndarray] = None  # optional per-step coverage in [0, 1]


@dataclass
class PushTDataBundle:
    public_train: List[EpisodeData]
    public_valid: List[EpisodeData]
    public_test: List[EpisodeData]
    human_train: List[EpisodeData]
    normalization: Dict[str, object]
    manifest_summary: Dict[str, object]


def _validate_and_load_human_episode(meta_path: Path) -> EpisodeData:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA_HUMAN or meta.get("accepted") is not True:
        raise ValueError(f"Invalid accepted human metadata: {meta_path}")
    if meta.get("human_interface") != "cv2_mouse_takeover":
        raise ValueError(f"Invalid human_interface in {meta_path}")
    seed = int(meta["scene_seed"])
    if not COLLECTION_SEED_MIN <= seed <= COLLECTION_SEED_MAX:
        raise ValueError(f"Human seed {seed} outside reserved collection range")
    npz_path = (meta_path.parent / meta["npz_file"]).resolve()
    if npz_path.parent != meta_path.parent.resolve() or npz_path.suffix != ".npz":
        raise ValueError(f"Unsafe human npz path: {npz_path}")
    if sha256_file(npz_path) != meta["npz_sha256"]:
        raise ValueError(f"Human npz SHA256 mismatch: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as arc:
        arrays = {k: arc[k] for k in arc.files}
    required = {"images", "agent_pos", "actions", "human", "coverage_after", "state_after"}
    if set(arrays) != required:
        raise ValueError(f"Unexpected human schema keys in {npz_path}: {set(arrays)}")
    human_mask = arrays["human"]
    if human_mask.dtype != np.bool_:
        raise ValueError("human mask must be bool")
    human_idx = np.flatnonzero(human_mask)
    if len(human_idx) == 0 or not np.all(human_mask[human_idx[0]:]):
        raise ValueError(f"Human takeover must be a contiguous suffix in {npz_path}")
    streak = 0
    for ctrl, cov in zip(human_mask, arrays["coverage_after"]):
        streak = streak + 1 if (ctrl and cov >= 0.95) else 0
    if int(human_mask.sum()) < 10 or streak < 10:
        raise ValueError(f"Human correction {npz_path} failed quality gate")

    imgs = arrays["images"][human_mask]
    if imgs.dtype != np.uint8:
        raise ValueError("Human images must be uint8")
    states = arrays["agent_pos"][human_mask].astype(np.float32)
    acts = arrays["actions"][human_mask].astype(np.float32)
    if not (np.isfinite(states).all() and np.isfinite(acts).all()):
        raise ValueError("Non-finite values in human correction")
    return EpisodeData(
        episode_id=f"human_{meta['id']}",
        images=np.ascontiguousarray(imgs),
        state=np.ascontiguousarray(states),
        actions=np.ascontiguousarray(acts),
        source="human",
        coverages=np.ascontiguousarray(arrays["coverage_after"][human_mask].astype(np.float32)),
    )


def _load_public_episodes(zarr_data, episode_ids: List[int], source_label: str) -> List[EpisodeData]:
    ends = np.r_[0, zarr_data["meta/episode_ends"][:]].astype(int)
    raw_imgs = zarr_data["data/img"][:]
    if np.issubdtype(raw_imgs.dtype, np.floating):
        raw_imgs = np.rint(raw_imgs).clip(0, 255).astype(np.uint8)
    elif raw_imgs.dtype != np.uint8:
        raw_imgs = raw_imgs.astype(np.uint8)
    raw_states = zarr_data["data/state"][:, :2].astype(np.float32)
    raw_actions = zarr_data["data/action"][:, :2].astype(np.float32)

    episodes: List[EpisodeData] = []
    for ep_id in episode_ids:
        s, e = int(ends[ep_id]), int(ends[ep_id + 1])
        # Exclude terminal row (e - 1), matching PJ7_Task5 reference_act.py
        if e - 1 <= s:
            raise ValueError(f"Episode {ep_id} too short after terminal exclusion")
        episodes.append(EpisodeData(
            episode_id=f"pub_{ep_id}",
            images=np.ascontiguousarray(raw_imgs[s:e - 1]),
            state=np.ascontiguousarray(raw_states[s:e - 1]),
            actions=np.ascontiguousarray(raw_actions[s:e - 1]),
            source=source_label,
        ))
    return episodes


def compute_training_normalization(
    train_episodes: List[EpisodeData],
    pred_horizon: int = 16,
    std_floor: float = 1e-6,
) -> Dict[str, object]:
    pos_all = np.concatenate([ep.state for ep in train_episodes], axis=0).astype(np.float64)
    act_all = np.concatenate([ep.actions for ep in train_episodes], axis=0).astype(np.float64)

    deltas = []
    for ep in train_episodes:
        L = len(ep.actions)
        for t in range(L):
            end = min(L, t + pred_horizon)
            deltas.append(ep.actions[t:end] - ep.state[t:t + 1])
    delta_all = np.concatenate(deltas, axis=0).astype(np.float64)

    return {
        "position_mean": pos_all.mean(axis=0).astype(np.float32).tolist(),
        "position_std": np.maximum(pos_all.std(axis=0), std_floor).astype(np.float32).tolist(),
        "action_mean": act_all.mean(axis=0).astype(np.float32).tolist(),
        "action_std": np.maximum(act_all.std(axis=0), std_floor).astype(np.float32).tolist(),
        "delta_mean": delta_all.mean(axis=0).astype(np.float32).tolist(),
        "delta_std": np.maximum(delta_all.std(axis=0), std_floor).astype(np.float32).tolist(),
        "minmax_low": [0.0, 0.0],
        "minmax_high": [512.0, 512.0],
        "std_floor": float(std_floor),
    }


def load_pusht_bundle(
    data_root: Optional[Path] = None,
    include_human: bool = True,
    pred_horizon: int = 16,
) -> PushTDataBundle:
    import zarr

    root = Path(data_root) if data_root is not None else default_baseline_data_root()
    source_json = root / "source.json"
    manifest = json.loads(source_json.read_text(encoding="utf-8"))
    zip_path = root / "pusht.zip"
    if zip_path.is_file() and sha256_file(zip_path) != manifest["archive_sha256"]:
        raise ValueError("pusht.zip SHA256 mismatch against source.json")

    zarr_rel = manifest["zarr_path"].replace("\\", "/")
    if zarr_rel.startswith("data/") and not (root / zarr_rel).exists():
        zarr_rel = zarr_rel[len("data/"):]
    zarr_path = root / zarr_rel
    zarr_data = zarr.open(str(zarr_path), mode="r")

    train_ids = list(manifest["splits"]["train_all"])
    valid_ids = list(manifest["splits"]["valid"])
    test_ids = list(manifest["splits"]["test"])
    if [len(train_ids), len(valid_ids), len(test_ids)] != [166, 20, 20]:
        raise ValueError("Expected fixed 166/20/20 split")
    if (set(train_ids) & (set(valid_ids) | set(test_ids))) or (set(valid_ids) & set(test_ids)):
        raise ValueError("Train/valid/test splits overlap")

    public_train = _load_public_episodes(zarr_data, train_ids, "public_train")
    public_valid = _load_public_episodes(zarr_data, valid_ids, "public_valid")
    public_test = _load_public_episodes(zarr_data, test_ids, "public_test")

    human_train: List[EpisodeData] = []
    if include_human:
        accepted_dir = root / "human_corrections" / "accepted"
        for meta_path in sorted(accepted_dir.glob("*.json")):
            human_train.append(_validate_and_load_human_episode(meta_path))
        if not human_train:
            raise ValueError(f"No accepted human corrections found in {accepted_dir}")

    norm_source = public_train + human_train
    normalization = compute_training_normalization(norm_source, pred_horizon=pred_horizon)

    summary = {
        "public_train_episodes": len(public_train),
        "public_train_windows": sum(len(ep.actions) for ep in public_train),
        "public_valid_episodes": len(public_valid),
        "public_valid_windows": sum(len(ep.actions) for ep in public_valid),
        "public_test_episodes": len(public_test),
        "public_test_windows": sum(len(ep.actions) for ep in public_test),
        "human_episodes": len(human_train),
        "human_windows": sum(len(ep.actions) for ep in human_train),
        "train_ids": train_ids,
        "valid_ids": valid_ids,
        "test_ids": test_ids,
        "archive_sha256": manifest["archive_sha256"],
    }
    fingerprint = hashlib.sha256(
        json.dumps({"summary": summary, "normalization": normalization}, sort_keys=True).encode()
    ).hexdigest()
    summary["dataset_fingerprint"] = fingerprint

    return PushTDataBundle(
        public_train=public_train,
        public_valid=public_valid,
        public_test=public_test,
        human_train=human_train,
        normalization=normalization,
        manifest_summary=summary,
    )


def _augment_sim2sim_frames(
    frames_uint8: np.ndarray,
    rng: np.random.Generator,
    outline_prob: float = 0.25,
) -> np.ndarray:
    """Apply photometric + synthetic MuJoCo outline jitter while keeping spatial goal fixed."""
    imgs = frames_uint8.astype(np.float32) / 255.0
    # Consistent episode-window photometric jitter across obs_horizon
    brightness = rng.uniform(0.92, 1.08)
    contrast = rng.uniform(0.92, 1.08)
    channel_gain = rng.uniform(0.96, 1.04, size=(1, 1, 1, 3)).astype(np.float32)
    mean = imgs.mean(axis=(1, 2, 3), keepdims=True)
    imgs = (imgs - mean) * contrast + mean
    imgs = imgs * brightness * channel_gain

    if rng.random() < outline_prob:
        blend = float(rng.uniform(0.20, 0.65))
        kernel = np.ones((3, 3), np.uint8)
        dark_rgb = np.array([40.0 / 255.0, 42.0 / 255.0, 50.0 / 255.0], dtype=np.float32)
        for i in range(imgs.shape[0]):
            fg = (frames_uint8[i].min(axis=2) < 235).astype(np.uint8)
            grad = cv2.morphologyEx(fg, cv2.MORPH_GRADIENT, kernel)
            edge_mask = grad > 0
            if np.any(edge_mask):
                imgs[i, edge_mask] = (1.0 - blend) * imgs[i, edge_mask] + blend * dark_rgb

    return np.clip(imgs, 0.0, 1.0)


class PushTSequenceDataset(Dataset):
    """Observation-history + action-chunk dataset over in-RAM Push-T episodes."""

    def __init__(
        self,
        episodes: List[EpisodeData],
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        train: bool = True,
        state_noise_std: float = 2.5,
        outline_aug_prob: float = 0.25,
        seed: int = 0,
    ) -> None:
        self.episodes = episodes
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.train = train
        self.state_noise_std = state_noise_std
        self.outline_aug_prob = outline_aug_prob
        self._rng = np.random.default_rng(seed)

        lengths = [len(ep.actions) for ep in episodes]
        self.offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
        self.total_windows = int(self.offsets[-1])

    def __len__(self) -> int:
        return self.total_windows

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        if not 0 <= index < self.total_windows:
            raise IndexError(index)
        ep_idx = int(np.searchsorted(self.offsets, index, side="right") - 1)
        ep = self.episodes[ep_idx]
        t = int(index - self.offsets[ep_idx])
        L = len(ep.actions)

        obs_indices = [max(0, t - self.obs_horizon + 1 + k) for k in range(self.obs_horizon)]
        raw_imgs = ep.images[obs_indices]  # (To, 96, 96, 3) uint8
        agent_pos = ep.state[obs_indices].copy()  # (To, 2) float32

        if self.train:
            imgs = _augment_sim2sim_frames(raw_imgs, self._rng, outline_prob=self.outline_aug_prob)
            if self.state_noise_std > 0:
                noise = self._rng.normal(0.0, self.state_noise_std, size=agent_pos.shape).astype(np.float32)
                agent_pos = np.clip(agent_pos + noise, 0.0, 512.0)
        else:
            imgs = raw_imgs.astype(np.float32) / 255.0

        # Transpose to (To, 3, 96, 96)
        imgs_chw = np.ascontiguousarray(imgs.transpose(0, 3, 1, 2))

        count = min(self.pred_horizon, L - t)
        actions = np.empty((self.pred_horizon, 2), dtype=np.float32)
        actions[:count] = ep.actions[t:t + count]
        if count < self.pred_horizon:
            # Edge-pad with last valid action for smooth Diffusion UNet1D targets
            actions[count:] = ep.actions[L - 1]
        valid_mask = np.arange(self.pred_horizon) < count

        return {
            "images": torch.from_numpy(imgs_chw),
            "agent_pos": torch.from_numpy(agent_pos),
            "actions": torch.from_numpy(actions),
            "action_valid_mask": torch.from_numpy(valid_mask),
        }


def sample_mixed_batch(
    public_ds: PushTSequenceDataset,
    human_ds: Optional[PushTSequenceDataset],
    batch_size: int,
    human_fraction: float,
    generator: torch.Generator,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Sample a reproducible mixed batch of public + human correction windows."""
    if human_ds is None or len(human_ds) == 0 or human_fraction <= 0.0:
        idx = torch.randint(len(public_ds), (batch_size,), generator=generator)
        samples = [public_ds[int(i)] for i in idx]
        return torch.utils.data.default_collate(samples), 0

    choose_human = torch.rand(batch_size, generator=generator) < human_fraction
    pub_idx = torch.randint(len(public_ds), (batch_size,), generator=generator)
    hum_idx = torch.randint(len(human_ds), (batch_size,), generator=generator)
    samples = [
        human_ds[int(hum_idx[i])] if bool(choose_human[i]) else public_ds[int(pub_idx[i])]
        for i in range(batch_size)
    ]
    return torch.utils.data.default_collate(samples), int(choose_human.sum().item())


class FastInRamDataset:
    """Pre-indexed tensor store for ultra-fast vectorized batch sampling + GPU Sim2Sim augmentation."""

    def __init__(
        self,
        episodes: List[EpisodeData],
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        preload_device: Optional[torch.device] = None,
        high_cov_threshold: float = 0.85,
        tail_frames: int = 0,
    ) -> None:
        imgs_list, pos_list, act_list, mask_list, cov_list, tail_idx_list = [], [], [], [], [], []
        for ep in episodes:
            L = len(ep.actions)
            # Transpose episode images once to (L, 3, 96, 96) uint8
            ep_chw = np.ascontiguousarray(ep.images.transpose(0, 3, 1, 2))
            tail_start = max(0, L - tail_frames) if tail_frames > 0 else L
            for t in range(L):
                idx_global = len(imgs_list)
                obs_idx = [max(0, t - obs_horizon + 1 + k) for k in range(obs_horizon)]
                imgs_list.append(ep_chw[obs_idx])
                pos_list.append(ep.state[obs_idx])
                count = min(pred_horizon, L - t)
                chunk = np.empty((pred_horizon, 2), dtype=np.float32)
                chunk[:count] = ep.actions[t:t + count]
                if count < pred_horizon:
                    chunk[count:] = ep.actions[L - 1]
                act_list.append(chunk)
                mask_list.append(
                    np.ones(pred_horizon, dtype=bool)
                    if ep.source in ("stationary_hold", "fine_push")
                    else (np.arange(pred_horizon) < count)
                )
                if ep.coverages is not None:
                    cov_list.append(float(ep.coverages[t]))
                if tail_frames > 0 and t >= tail_start:
                    tail_idx_list.append(idx_global)

        self.images = torch.from_numpy(np.stack(imgs_list, axis=0))         # (N, To, 3, 96, 96) uint8
        self.agent_pos = torch.from_numpy(np.stack(pos_list, axis=0))       # (N, To, 2) float32
        self.actions = torch.from_numpy(np.stack(act_list, axis=0))         # (N, K, 2) float32
        self.valid_mask = torch.from_numpy(np.stack(mask_list, axis=0))     # (N, K) bool
        self.high_cov_indices: Optional[torch.Tensor] = None
        if len(cov_list) == len(imgs_list):
            hc = np.flatnonzero(np.asarray(cov_list) >= high_cov_threshold)
            if len(hc) > 0:
                self.high_cov_indices = torch.from_numpy(hc.astype(np.int64))
        self.tail_indices: Optional[torch.Tensor] = (
            torch.tensor(tail_idx_list, dtype=torch.long) if len(tail_idx_list) > 0 else None
        )
        if preload_device is not None:
            self.images = self.images.to(preload_device)
            self.agent_pos = self.agent_pos.to(preload_device)
            self.actions = self.actions.to(preload_device)
            self.valid_mask = self.valid_mask.to(preload_device)
            if self.high_cov_indices is not None:
                self.high_cov_indices = self.high_cov_indices.to(preload_device)
            if self.tail_indices is not None:
                self.tail_indices = self.tail_indices.to(preload_device)
        self.n = len(self.images)

    def __len__(self) -> int:
        return self.n


def build_stationary_hold_dataset(
    human_episodes: Optional[List[EpisodeData]] = None,
    num_samples: int = 2000,
    obs_horizon: int = 2,
    pred_horizon: int = 16,
    seed: int = 42000,
    cache_path: Optional[Path] = None,
    preload_device: Optional[torch.device] = None,
    min_cov: float = 0.935,
) -> FastInRamDataset:
    """Generate/load clean stationary-hold windows at >=min_cov coverage where target action == agent_pos."""
    if cache_path is not None and Path(cache_path).is_file():
        with np.load(cache_path, allow_pickle=False) as arc:
            imgs = arc["images"]
            states = arc["states"]
        eps = [
            EpisodeData(
                episode_id=f"hold_{i}",
                images=imgs[i : i + 1],
                state=states[i : i + 1],
                actions=states[i : i + 1],
                source="stationary_hold",
            )
            for i in range(len(imgs))
        ]
        return FastInRamDataset(eps, obs_horizon=obs_horizon, pred_horizon=pred_horizon, preload_device=preload_device)

    import gymnasium as gym
    import gym_pusht  # noqa: F401
    from gym_pusht.envs.pusht import pymunk_to_shapely

    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        observation_width=96,
        observation_height=96,
    ).unwrapped
    env.reset(seed=10000)
    goal_geom = pymunk_to_shapely(env.get_goal_pose_body(env.goal_pose), env.block.shapes)
    rng = np.random.default_rng(seed)

    xy_span = 4.0 if min_cov >= 0.955 else 6.5
    ang_span = 0.055 if min_cov >= 0.955 else 0.10
    max_attempts = num_samples * (50 if min_cov >= 0.955 else 30)

    imgs_buf = []
    states_buf = []
    covs_buf = []
    try:
        attempts = 0
        while len(imgs_buf) < num_samples and attempts < max_attempts:
            attempts += 1
            bx = 256.0 + float(rng.uniform(-xy_span, xy_span))
            by = 256.0 + float(rng.uniform(-xy_span, xy_span))
            ang = float(np.pi / 4.0 + rng.uniform(-ang_span, ang_span))
            if rng.random() < 0.65:
                r = float(rng.uniform(28.0, 85.0))
                theta = float(rng.uniform(-np.pi, np.pi))
                ax = float(np.clip(bx + r * np.cos(theta), 45.0, 467.0))
                ay = float(np.clip(by + r * np.sin(theta), 45.0, 467.0))
            else:
                ax = float(rng.uniform(45.0, 467.0))
                ay = float(rng.uniform(45.0, 467.0))
            env._set_state([ax, ay, bx, by, ang])
            block_geom = pymunk_to_shapely(env.block, env.block.shapes)
            cov = float(goal_geom.intersection(block_geom).area / goal_geom.area)
            if cov < min_cov:
                continue
            # Check distance between agent circle (r=15) and block polygon (>17.5px)
            from shapely.geometry import Point
            if block_geom.distance(Point(ax, ay)) < 17.5:
                continue
            obs = env.get_obs()
            imgs_buf.append(obs["pixels"].copy())
            states_buf.append(np.array([ax, ay], dtype=np.float32))
            covs_buf.append(cov)
    finally:
        env.close()

    # Also include stationary hold anchors from human corrections meeting threshold
    human_min_cov = max(0.95, min_cov)
    if human_episodes:
        for ep in human_episodes:
            if ep.coverages is None:
                continue
            for t in range(len(ep.actions)):
                c = float(ep.coverages[t])
                if c >= human_min_cov:
                    imgs_buf.append(ep.images[t].copy())
                    states_buf.append(ep.state[t].copy())
                    covs_buf.append(c)

    if covs_buf:
        q = np.quantile(np.asarray(covs_buf, dtype=np.float32), [0.0, 0.25, 0.5, 0.75, 1.0])
        print(
            f"[hold_cache min_cov={min_cov:.3f}] n={len(imgs_buf)}, "
            f"cov_quantiles=[{q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f}, {q[3]:.4f}, {q[4]:.4f}]",
            flush=True,
        )

    imgs_arr = np.stack(imgs_buf, axis=0).astype(np.uint8)
    states_arr = np.stack(states_buf, axis=0).astype(np.float32)
    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, images=imgs_arr, states=states_arr)

    eps = [
        EpisodeData(
            episode_id=f"hold_{i}",
            images=imgs_arr[i : i + 1],
            state=states_arr[i : i + 1],
            actions=states_arr[i : i + 1],
            source="stationary_hold",
        )
        for i in range(len(imgs_arr))
    ]
    return FastInRamDataset(eps, obs_horizon=obs_horizon, pred_horizon=pred_horizon, preload_device=preload_device)


def _wrap_and_push_waypoints(
    ax: float,
    ay: float,
    block_geom,
    p_edge: np.ndarray,
    n_in: np.ndarray,
    push_depth: float,
) -> Optional[np.ndarray]:
    """Build collision-free wrap-around waypoints + slow fine micro-push + 12-step static hold."""
    from shapely.geometry import LineString, Point

    p_standoff = np.clip(p_edge - 26.0 * n_in, 24.0, 488.0)
    if block_geom.buffer(17.0).contains(Point(float(p_standoff[0]), float(p_standoff[1]))):
        return None
    p_contact = np.clip(p_edge - 15.5 * n_in, 24.0, 488.0)
    p_push = np.clip(p_edge - (15.5 - push_depth) * n_in, 24.0, 488.0)

    ring = block_geom.buffer(27.0).exterior
    ring_len = float(ring.length)
    s0 = float(ring.project(Point(ax, ay)))
    s1 = float(ring.project(Point(float(p_standoff[0]), float(p_standoff[1]))))
    p_ring0 = np.array([ring.interpolate(s0).x, ring.interpolate(s0).y], dtype=np.float32)

    pts = []
    cur = np.array([ax, ay], dtype=np.float32)
    if np.linalg.norm(p_ring0 - cur) > 3.0:
        if LineString([(ax, ay), (float(p_ring0[0]), float(p_ring0[1]))]).intersects(block_geom.buffer(18.0)):
            return None
        n_seg = max(1, int(np.ceil(np.linalg.norm(p_ring0 - cur) / 14.0)))
        for k in range(1, n_seg + 1):
            pts.append(cur + (k / n_seg) * (p_ring0 - cur))

    delta_fwd = (s1 - s0) % ring_len
    delta_bwd = (s0 - s1) % ring_len
    if delta_fwd <= delta_bwd:
        arc_len = delta_fwd
        direction = 1.0
    else:
        arc_len = delta_bwd
        direction = -1.0

    n_arc = max(1, int(np.ceil(arc_len / 12.0))) if arc_len > 3.0 else 0
    for k in range(1, n_arc + 1):
        sk = (s0 + direction * (k / n_arc) * arc_len) % ring_len
        q = ring.interpolate(sk)
        pts.append(np.array([q.x, q.y], dtype=np.float32))

    last = pts[-1] if pts else cur
    if np.linalg.norm(p_standoff - last) > 2.0:
        pts.append(p_standoff.astype(np.float32))
    # Pause one step at standoff to damp tangential momentum before contact.
    pts.append(p_standoff.astype(np.float32))
    pts.append(p_contact.astype(np.float32))

    # Gentle 3-4 step micro-push + 12-step stationary hold at p_push
    n_push_steps = 4 if push_depth > 7.0 else 3
    for k in range(1, n_push_steps + 1):
        pts.append((p_contact + (k / n_push_steps) * (p_push - p_contact)).astype(np.float32))
    for _ in range(12):
        pts.append(p_push.astype(np.float32))

    if len(pts) > 58:
        return None
    return np.clip(np.stack(pts, axis=0), 16.0, 496.0).astype(np.float32)


def build_fine_push_dataset(
    num_episodes: int = 240,
    obs_horizon: int = 2,
    pred_horizon: int = 16,
    init_cov_range: Tuple[float, float] = (0.895, 0.948),
    target_min_cov: float = 0.960,
    min_gain: float = 0.018,
    seed: int = 53000,
    cache_path: Optional[Path] = None,
    preload_device: Optional[torch.device] = None,
) -> FastInRamDataset:
    """Generate/load physics-verified active micro-push trajectories ([89.5%,94.8%] -> >=96.0% + 12-step hold)."""
    if cache_path is not None and Path(cache_path).is_file():
        with np.load(cache_path, allow_pickle=False) as arc:
            imgs = arc["images"]
            states = arc["states"]
            actions = arc["actions"]
            covs = arc["coverages"]
            lengths = arc["lengths"]
        eps: List[EpisodeData] = []
        offset = 0
        for i, L in enumerate(lengths):
            L = int(L)
            eps.append(
                EpisodeData(
                    episode_id=f"fine_push_{i}",
                    images=imgs[offset:offset + L],
                    state=states[offset:offset + L],
                    actions=actions[offset:offset + L],
                    source="fine_push",
                    coverages=covs[offset:offset + L],
                )
            )
            offset += L
        return FastInRamDataset(eps, obs_horizon=obs_horizon, pred_horizon=pred_horizon, preload_device=preload_device)

    import gymnasium as gym
    import gym_pusht  # noqa: F401
    from gym_pusht.envs.pusht import pymunk_to_shapely
    from shapely.geometry import Point
    from shapely.ops import unary_union

    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        observation_width=96,
        observation_height=96,
    ).unwrapped
    env.reset(seed=10000)
    env_fast = gym.make("gym_pusht/PushT-v0", obs_type="state").unwrapped
    env_fast.reset(seed=10000)
    goal_geom = pymunk_to_shapely(env.get_goal_pose_body(env.goal_pose), env.block.shapes)
    rng = np.random.default_rng(seed)

    def _set_clean_state(e, st):
        e.agent.velocity = (0.0, 0.0)
        e.block.velocity = (0.0, 0.0)
        e.block.angular_velocity = 0.0
        e._set_state(st)
        e.agent.velocity = (0.0, 0.0)
        e.block.velocity = (0.0, 0.0)
        e.block.angular_velocity = 0.0

    ep_list: List[EpisodeData] = []
    init_covs, final_mins = [], []
    attempts = 0
    max_attempts = num_episodes * 150

    try:
        while len(ep_list) < num_episodes and attempts < max_attempts:
            attempts += 1
            bx = 256.0 + float(rng.uniform(-7.0, 7.0))
            by = 256.0 + float(rng.uniform(-7.0, 7.0))
            ang = float(np.pi / 4.0 + rng.uniform(-0.10, 0.10))

            _set_clean_state(env_fast, [450.0, 450.0, bx, by, ang])
            block_geom = unary_union(pymunk_to_shapely(env_fast.block, env_fast.block.shapes))
            if block_geom.geom_type != "Polygon":
                block_geom = block_geom.buffer(0.1)
            cov0 = float(goal_geom.intersection(block_geom).area / goal_geom.area)
            if not (init_cov_range[0] <= cov0 <= init_cov_range[1]):
                continue

            ext = block_geom.exterior
            ext_len = float(ext.length)

            # Stage 1: fast physics screening (no rendering) across 12 edge points x 4 push depths.
            candidates = []
            for k in range(12):
                s = (k + 0.5) / 12.0 * ext_len
                pt = ext.interpolate(s)
                pt_next = ext.interpolate((s + 1.5) % ext_len)
                tang = np.array([pt_next.x - pt.x, pt_next.y - pt.y], dtype=np.float32)
                tnorm = float(np.linalg.norm(tang))
                if tnorm < 1e-6:
                    continue
                tang /= tnorm
                n_in = np.array([-tang[1], tang[0]], dtype=np.float32)
                if not block_geom.contains(Point(float(pt.x + 2.0 * n_in[0]), float(pt.y + 2.0 * n_in[1]))):
                    n_in = -n_in
                    if not block_geom.contains(Point(float(pt.x + 2.0 * n_in[0]), float(pt.y + 2.0 * n_in[1]))):
                        continue
                p_edge = np.array([pt.x, pt.y], dtype=np.float32)
                p0 = np.clip(p_edge - 26.0 * n_in, 24.0, 488.0)
                if block_geom.buffer(17.0).contains(Point(float(p0[0]), float(p0[1]))):
                    continue
                p1 = np.clip(p_edge - 15.5 * n_in, 24.0, 488.0)

                best_edge_cov = -1.0
                for depth in (4.0, 7.0, 10.0, 14.0):
                    p2 = np.clip(p_edge - (15.5 - depth) * n_in, 24.0, 488.0)
                    _set_clean_state(env_fast, [float(p0[0]), float(p0[1]), bx, by, ang])
                    n_push = 4 if depth > 7.0 else 3
                    acts_s = [p1] + [p1 + (j / n_push) * (p2 - p1) for j in range(1, n_push + 1)] + [p2, p2, p2, p2]
                    c = cov0
                    for act_s in acts_s:
                        _, _, _, _, info_s = env_fast.step(act_s.astype(np.float32))
                        c = float(info_s["coverage"])
                    if c >= target_min_cov and (c - cov0) >= min_gain:
                        candidates.append((c, p_edge, n_in, depth))
                    if c > best_edge_cov:
                        best_edge_cov = c
                if best_edge_cov >= 0.972:
                    break

            if not candidates:
                continue
            candidates.sort(key=lambda x: x[0], reverse=True)

            # Stage 2: verify full wrap-around + hold in fast state env, then render accepted trajectory once.
            best_ep = None
            for _, p_edge, n_in, depth in candidates[:3]:
                for _ in range(4):
                    if rng.random() < 0.70:
                        r = float(rng.uniform(45.0, 95.0))
                        theta = float(rng.uniform(-np.pi, np.pi))
                        ax = float(np.clip(bx + r * np.cos(theta), 55.0, 457.0))
                        ay = float(np.clip(by + r * np.sin(theta), 55.0, 457.0))
                    else:
                        ax = float(rng.uniform(55.0, 457.0))
                        ay = float(rng.uniform(55.0, 457.0))
                    if block_geom.distance(Point(ax, ay)) < 28.0:
                        continue
                    wpts = _wrap_and_push_waypoints(ax, ay, block_geom, p_edge, n_in, depth)
                    if wpts is None:
                        continue

                    _set_clean_state(env_fast, [ax, ay, bx, by, ang])
                    covs_fast = [cov0]
                    clean = True
                    for idx_w, act in enumerate(wpts):
                        _, _, _, _, info = env_fast.step(act)
                        cov_t = float(info["coverage"])
                        if idx_w < len(wpts) - 15 and cov_t < cov0 - 0.025:
                            clean = False
                            break
                        if idx_w + 1 < len(wpts):
                            covs_fast.append(cov_t)
                    if not clean or len(covs_fast) < 15:
                        continue
                    tail_min_fast = min(covs_fast[-10:])
                    if tail_min_fast < target_min_cov or (tail_min_fast - cov0) < min_gain:
                        continue

                    _set_clean_state(env, [ax, ay, bx, by, ang])
                    obs0 = env.get_obs()
                    imgs_ep = [obs0["pixels"].copy()]
                    states_ep = [np.asarray(obs0["agent_pos"], dtype=np.float32).copy()]
                    acts_ep = [wpts[0].copy()]
                    covs_ep = [cov0]
                    clean_r = True
                    for idx_w, act in enumerate(wpts):
                        obs, _, _, _, info = env.step(act)
                        cov_t = float(info["coverage"])
                        if idx_w < len(wpts) - 15 and cov_t < cov0 - 0.025:
                            clean_r = False
                            break
                        if idx_w + 1 < len(wpts):
                            imgs_ep.append(obs["pixels"].copy())
                            states_ep.append(np.asarray(obs["agent_pos"], dtype=np.float32).copy())
                            acts_ep.append(wpts[idx_w + 1].copy())
                            covs_ep.append(cov_t)
                    if not clean_r or len(covs_ep) < 15:
                        continue
                    tail_min = min(covs_ep[-10:])
                    if tail_min >= target_min_cov and (tail_min - cov0) >= min_gain:
                        best_ep = EpisodeData(
                            episode_id=f"fine_push_{len(ep_list)}",
                            images=np.stack(imgs_ep, axis=0).astype(np.uint8),
                            state=np.stack(states_ep, axis=0).astype(np.float32),
                            actions=np.stack(acts_ep, axis=0).astype(np.float32),
                            source="fine_push",
                            coverages=np.asarray(covs_ep, dtype=np.float32),
                        )
                        break
                if best_ep is not None:
                    break

            if best_ep is not None:
                ep_list.append(best_ep)
                init_covs.append(cov0)
                final_mins.append(float(np.min(best_ep.coverages[-10:])))
                if len(ep_list) % 40 == 0:
                    print(f"[fine_push] {len(ep_list)}/{num_episodes} eps (attempts={attempts})", flush=True)

    finally:
        env_fast.close()
        env.close()

    if not ep_list:
        raise RuntimeError("Failed to generate any valid fine_push episodes")

    all_imgs = np.concatenate([e.images for e in ep_list], axis=0).astype(np.uint8)
    all_states = np.concatenate([e.state for e in ep_list], axis=0).astype(np.float32)
    all_acts = np.concatenate([e.actions for e in ep_list], axis=0).astype(np.float32)
    all_covs = np.concatenate([e.coverages for e in ep_list], axis=0).astype(np.float32)
    lengths = np.asarray([len(e.actions) for e in ep_list], dtype=np.int32)

    print(
        f"[fine_push_cache] eps={len(ep_list)}, frames={len(all_imgs)}, "
        f"init_cov_med={float(np.median(init_covs)):.4f}, "
        f"tail_min_cov=[{min(final_mins):.4f}, {float(np.median(final_mins)):.4f}, {max(final_mins):.4f}]",
        flush=True,
    )

    if cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            images=all_imgs,
            states=all_states,
            actions=all_acts,
            coverages=all_covs,
            lengths=lengths,
        )

    return FastInRamDataset(ep_list, obs_horizon=obs_horizon, pred_horizon=pred_horizon, preload_device=preload_device)


def load_npz_dataset(
    npz_path: Path,
    source: str = "panda_rs",
    obs_horizon: int = 2,
    pred_horizon: int = 16,
    preload_device: Optional[torch.device] = None,
    high_cov_threshold: float = 0.90,
) -> FastInRamDataset:
    """Load an episode-packed .npz trajectory dataset into FastInRamDataset."""
    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=False) as arc:
        imgs = arc["images"]
        states = arc["states"]
        actions = arc["actions"]
        covs = arc["coverages"]
        lengths = arc["lengths"]

    eps: List[EpisodeData] = []
    offset = 0
    for i, length in enumerate(lengths):
        ep_len = int(length)
        eps.append(
            EpisodeData(
                episode_id=f"{source}_{i}",
                images=imgs[offset:offset + ep_len],
                state=states[offset:offset + ep_len],
                actions=actions[offset:offset + ep_len],
                source=source,
                coverages=covs[offset:offset + ep_len],
            )
        )
        offset += ep_len
    return FastInRamDataset(
        eps,
        obs_horizon=obs_horizon,
        pred_horizon=pred_horizon,
        preload_device=preload_device,
        high_cov_threshold=high_cov_threshold,
    )


def sample_fast_mixed_batch(
    pub: FastInRamDataset,
    hum: Optional[FastInRamDataset],
    batch_size: int,
    human_fraction: float,
    generator: torch.Generator,
    device: torch.device,
    state_noise_std: float = 2.5,
    outline_aug_prob: float = 0.25,
    hold_ds: Optional[FastInRamDataset] = None,
    hold_fraction: float = 0.0,
    high_cov_human_prob: float = 0.50,
    pub_tail_prob: float = 0.0,
    fine_push_ds: Optional[FastInRamDataset] = None,
    fine_push_fraction: float = 0.0,
    panda_rs_ds: Optional[FastInRamDataset] = None,
    panda_rs_fraction: float = 0.0,
    panda_rs_high_cov_prob: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a mixed batch (public + human + stationary hold + fine_push + panda_rs) and augment."""
    store_dev = pub.images.device
    n_hold = int(round(batch_size * hold_fraction)) if (hold_ds is not None and len(hold_ds) > 0 and hold_fraction > 0.0) else 0
    n_hum = int(round(batch_size * human_fraction)) if (hum is not None and len(hum) > 0 and human_fraction > 0.0) else 0
    n_fp = int(round(batch_size * fine_push_fraction)) if (fine_push_ds is not None and len(fine_push_ds) > 0 and fine_push_fraction > 0.0) else 0
    n_rs = int(round(batch_size * panda_rs_fraction)) if (panda_rs_ds is not None and len(panda_rs_ds) > 0 and panda_rs_fraction > 0.0) else 0
    n_pub = max(0, batch_size - n_hold - n_hum - n_fp - n_rs)

    imgs_parts, pos_parts, act_parts, mask_parts = [], [], [], []
    if n_pub > 0:
        if pub.tail_indices is not None and pub_tail_prob > 0.0:
            n_tail = int(round(n_pub * pub_tail_prob))
            n_reg = n_pub - n_tail
            t_sel = torch.randint(len(pub.tail_indices), (n_tail,), generator=generator).to(pub.tail_indices.device)
            p_idx_tail = pub.tail_indices[t_sel]
            p_idx_reg = torch.randint(len(pub), (n_reg,), generator=generator).to(store_dev)
            p_idx = torch.cat([p_idx_tail, p_idx_reg], dim=0)
        else:
            p_idx = torch.randint(len(pub), (n_pub,), generator=generator).to(store_dev)
        imgs_parts.append(pub.images[p_idx])
        pos_parts.append(pub.agent_pos[p_idx])
        act_parts.append(pub.actions[p_idx])
        mask_parts.append(pub.valid_mask[p_idx])
    if n_hum > 0 and hum is not None:
        if hum.high_cov_indices is not None and high_cov_human_prob > 0.0:
            n_hc = int(round(n_hum * high_cov_human_prob))
            n_reg = n_hum - n_hc
            hc_sel = torch.randint(len(hum.high_cov_indices), (n_hc,), generator=generator).to(hum.high_cov_indices.device)
            h_idx_hc = hum.high_cov_indices[hc_sel]
            h_idx_reg = torch.randint(len(hum), (n_reg,), generator=generator).to(hum.images.device)
            h_idx = torch.cat([h_idx_hc, h_idx_reg], dim=0)
        else:
            h_idx = torch.randint(len(hum), (n_hum,), generator=generator).to(hum.images.device)
        imgs_parts.append(hum.images[h_idx])
        pos_parts.append(hum.agent_pos[h_idx])
        act_parts.append(hum.actions[h_idx])
        mask_parts.append(hum.valid_mask[h_idx])
    if n_hold > 0 and hold_ds is not None:
        hd_idx = torch.randint(len(hold_ds), (n_hold,), generator=generator).to(hold_ds.images.device)
        imgs_parts.append(hold_ds.images[hd_idx])
        pos_parts.append(hold_ds.agent_pos[hd_idx])
        act_parts.append(hold_ds.actions[hd_idx])
        mask_parts.append(hold_ds.valid_mask[hd_idx])
    if n_fp > 0 and fine_push_ds is not None:
        fp_idx = torch.randint(len(fine_push_ds), (n_fp,), generator=generator).to(fine_push_ds.images.device)
        imgs_parts.append(fine_push_ds.images[fp_idx])
        pos_parts.append(fine_push_ds.agent_pos[fp_idx])
        act_parts.append(fine_push_ds.actions[fp_idx])
        mask_parts.append(fine_push_ds.valid_mask[fp_idx])
    if n_rs > 0 and panda_rs_ds is not None:
        if panda_rs_ds.high_cov_indices is not None and panda_rs_high_cov_prob > 0.0:
            n_rs_hc = int(round(n_rs * panda_rs_high_cov_prob))
            n_rs_reg = n_rs - n_rs_hc
            rs_hc_sel = torch.randint(len(panda_rs_ds.high_cov_indices), (n_rs_hc,), generator=generator).to(panda_rs_ds.high_cov_indices.device)
            rs_idx_hc = panda_rs_ds.high_cov_indices[rs_hc_sel]
            rs_idx_reg = torch.randint(len(panda_rs_ds), (n_rs_reg,), generator=generator).to(panda_rs_ds.images.device)
            rs_idx = torch.cat([rs_idx_hc, rs_idx_reg], dim=0)
        else:
            rs_idx = torch.randint(len(panda_rs_ds), (n_rs,), generator=generator).to(panda_rs_ds.images.device)
        imgs_parts.append(panda_rs_ds.images[rs_idx])
        pos_parts.append(panda_rs_ds.agent_pos[rs_idx])
        act_parts.append(panda_rs_ds.actions[rs_idx])
        mask_parts.append(panda_rs_ds.valid_mask[rs_idx])

    imgs = torch.cat(imgs_parts, dim=0).to(device, non_blocking=True)
    pos_clean = torch.cat(pos_parts, dim=0).to(device, non_blocking=True)
    acts = torch.cat(act_parts, dim=0).to(device, non_blocking=True)
    mask = torch.cat(mask_parts, dim=0).to(device, non_blocking=True)

    imgs_f = imgs.float() / 255.0
    B, To, C, H, W = imgs_f.shape

    # Photometric jitter (brightness, contrast, slight RGB channel gain) consistent across obs_horizon
    brightness = torch.empty((B, 1, 1, 1, 1), device=device).uniform_(0.92, 1.08)
    contrast = torch.empty((B, 1, 1, 1, 1), device=device).uniform_(0.92, 1.08)
    ch_gain = torch.empty((B, 1, 3, 1, 1), device=device).uniform_(0.96, 1.04)
    mean = imgs_f.mean(dim=(2, 3, 4), keepdim=True)
    imgs_f = (imgs_f - mean) * contrast + mean
    imgs_f = imgs_f * brightness * ch_gain

    # Synthetic MuJoCo outline augmentation via GPU morphological gradient
    if outline_aug_prob > 0.0:
        flat_f = imgs_f.reshape(B * To, C, H, W)
        fg = (imgs.reshape(B * To, C, H, W).amin(dim=1, keepdim=True) < 235).float()
        dilated = torch.nn.functional.max_pool2d(fg, kernel_size=3, stride=1, padding=1)
        eroded = -torch.nn.functional.max_pool2d(-fg, kernel_size=3, stride=1, padding=1)
        edge = (dilated - eroded) > 0.5
        apply_mask = (torch.rand((B, 1, 1, 1), device=device) < outline_aug_prob).expand(B, To, 1, 1).reshape(B * To, 1, 1, 1)
        edge = edge & apply_mask
        blend = torch.empty((B * To, 1, 1, 1), device=device).uniform_(0.20, 0.65)
        dark = imgs_f.new_tensor([40.0 / 255.0, 42.0 / 255.0, 50.0 / 255.0]).view(1, 3, 1, 1)
        flat_f = torch.where(edge.expand_as(flat_f), (1.0 - blend) * flat_f + blend * dark, flat_f)
        imgs_f = flat_f.reshape(B, To, C, H, W)

    imgs_f = imgs_f.clamp_(0.0, 1.0)
    if state_noise_std > 0.0:
        pos_noisy = (pos_clean + torch.randn_like(pos_clean) * state_noise_std).clamp_(0.0, 512.0)
    else:
        pos_noisy = pos_clean
    return imgs_f, pos_noisy, pos_clean, acts, mask


GOAL_CROP_LO = 146
GOAL_CROP_HI = 366


def extract_dual_views(img_full: np.ndarray) -> np.ndarray:
    """Build (96, 96, 6) uint8 [global_96, goal_crop_96] from a square board image."""
    h, w = img_full.shape[:2]
    assert h == w, f"Expected square Push-T render, got {img_full.shape}"
    global_96 = cv2.resize(img_full, (96, 96), interpolation=cv2.INTER_AREA)
    y0 = max(0, int(round((GOAL_CROP_LO / 512.0) * h)))
    y1 = min(h, int(round((GOAL_CROP_HI / 512.0) * h)))
    crop_96 = cv2.resize(img_full[y0:y1, y0:y1], (96, 96), interpolation=cv2.INTER_AREA)
    return np.concatenate([global_96, crop_96], axis=-1)


class CompactDualViewDataset:
    """Memory-efficient dual-view trajectory store backed by mmap-able frames.npy (N, 6, 96, 96)."""

    def __init__(
        self,
        data_dir: Path,
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        high_cov_threshold: float = 0.88,
        mmap: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.frames = np.load(self.data_dir / "frames.npy", mmap_mode="r" if mmap else None)
        states = np.load(self.data_dir / "states.npy", allow_pickle=False).astype(np.float32)
        actions = np.load(self.data_dir / "actions.npy", allow_pickle=False).astype(np.float32)
        covs = np.load(self.data_dir / "coverages.npy", allow_pickle=False).astype(np.float32)
        lengths = np.load(self.data_dir / "lengths.npy", allow_pickle=False).astype(np.int32)

        n_total = len(states)
        assert len(self.frames) == n_total and len(actions) == n_total and len(covs) == n_total

        obs_idx_list = []
        pos_list = []
        act_list = []
        offset = 0
        for ep_len in lengths:
            ep_len = int(ep_len)
            ep_states = states[offset : offset + ep_len]
            ep_actions = actions[offset : offset + ep_len]
            for t in range(ep_len):
                local_obs = [max(0, t - obs_horizon + 1 + k) for k in range(obs_horizon)]
                obs_idx_list.append([offset + j for j in local_obs])
                pos_list.append(ep_states[local_obs])
                count = min(pred_horizon, ep_len - t)
                chunk = np.empty((pred_horizon, 2), dtype=np.float32)
                chunk[:count] = ep_actions[t : t + count]
                if count < pred_horizon:
                    chunk[count:] = ep_actions[ep_len - 1]
                act_list.append(chunk)
            offset += ep_len

        self.obs_idx = np.asarray(obs_idx_list, dtype=np.int64)
        self.agent_pos = torch.from_numpy(np.stack(pos_list, axis=0))
        self.actions = torch.from_numpy(np.stack(act_list, axis=0))
        self.valid_mask = torch.ones((n_total, pred_horizon), dtype=torch.bool)
        hc = np.flatnonzero(covs >= high_cov_threshold)
        self.high_cov_indices = hc.astype(np.int64) if len(hc) > 0 else None
        self.n = n_total

    def __len__(self) -> int:
        return self.n


def _apply_morph_outline(imgs_rgb: torch.Tensor, imgs_f: torch.Tensor, apply_mask: torch.Tensor) -> torch.Tensor:
    B, To, _, H, W = imgs_f.shape
    flat_f = imgs_f.reshape(B * To, 3, H, W)
    fg = (imgs_rgb.reshape(B * To, 3, H, W).amin(dim=1, keepdim=True) < 235).float()
    dilated = torch.nn.functional.max_pool2d(fg, kernel_size=3, stride=1, padding=1)
    eroded = -torch.nn.functional.max_pool2d(-fg, kernel_size=3, stride=1, padding=1)
    edge = ((dilated - eroded) > 0.5) & apply_mask
    blend = torch.empty((B * To, 1, 1, 1), device=imgs_f.device).uniform_(0.20, 0.65)
    dark = imgs_f.new_tensor([40.0 / 255.0, 42.0 / 255.0, 50.0 / 255.0]).view(1, 3, 1, 1)
    flat_f = torch.where(edge.expand_as(flat_f), (1.0 - blend) * flat_f + blend * dark, flat_f)
    return flat_f.reshape(B, To, 3, H, W)


def sample_dual_view_batch(
    main_ds: CompactDualViewDataset,
    dagger_ds: Optional[CompactDualViewDataset],
    batch_size: int,
    dagger_fraction: float,
    high_cov_prob: float,
    generator: torch.Generator,
    device: torch.device,
    state_noise_std: float = 2.0,
    outline_aug_prob: float = 0.30,
    extra_ds: Optional[CompactDualViewDataset] = None,
    extra_fraction: float = 0.0,
    hold_ds: Optional[CompactDualViewDataset] = None,
    hold_fraction: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a dual-view (B, 2, 6, 96, 96) batch from mmap datasets with Sim2Sim augmentation."""
    n_dag = int(round(batch_size * dagger_fraction)) if (dagger_ds is not None and len(dagger_ds) > 0 and dagger_fraction > 0.0) else 0
    n_ext = int(round(batch_size * extra_fraction)) if (extra_ds is not None and len(extra_ds) > 0 and extra_fraction > 0.0) else 0
    n_hold = int(round(batch_size * hold_fraction)) if (hold_ds is not None and len(hold_ds) > 0 and hold_fraction > 0.0) else 0
    n_main = max(0, batch_size - n_dag - n_ext - n_hold)

    def _draw_indices(ds: CompactDualViewDataset, count: int, hc_prob: float) -> np.ndarray:
        if count <= 0:
            return np.empty(0, dtype=np.int64)
        if ds.high_cov_indices is not None and hc_prob > 0.0:
            n_hc = int(round(count * hc_prob))
            n_reg = count - n_hc
            hc_sel = torch.randint(len(ds.high_cov_indices), (n_hc,), generator=generator).numpy()
            reg_sel = torch.randint(len(ds), (n_reg,), generator=generator).numpy()
            return np.concatenate([ds.high_cov_indices[hc_sel], reg_sel], axis=0)
        return torch.randint(len(ds), (count,), generator=generator).numpy()

    imgs_parts, pos_parts, act_parts, mask_parts = [], [], [], []
    for ds_item, cnt_item, hc_p in (
        (main_ds, n_main, high_cov_prob),
        (extra_ds, n_ext, high_cov_prob),
        (dagger_ds, n_dag, high_cov_prob),
        (hold_ds, n_hold, 0.0),
    ):
        if cnt_item > 0 and ds_item is not None:
            idx_draw = _draw_indices(ds_item, cnt_item, hc_p)
            imgs_parts.append(torch.from_numpy(np.asarray(ds_item.frames[ds_item.obs_idx[idx_draw]])))
            pos_parts.append(ds_item.agent_pos[idx_draw])
            act_parts.append(ds_item.actions[idx_draw])
            mask_parts.append(ds_item.valid_mask[idx_draw])

    imgs = torch.cat(imgs_parts, dim=0).to(device, non_blocking=True)
    pos_clean = torch.cat(pos_parts, dim=0).to(device, non_blocking=True)
    acts = torch.cat(act_parts, dim=0).to(device, non_blocking=True)
    mask = torch.cat(mask_parts, dim=0).to(device, non_blocking=True)

    imgs_f = imgs.float() / 255.0
    B, To, C, H, W = imgs_f.shape
    brightness = torch.empty((B, 1, 1, 1, 1), device=device).uniform_(0.92, 1.08)
    contrast = torch.empty((B, 1, 1, 1, 1), device=device).uniform_(0.92, 1.08)
    ch_gain = torch.empty((B, 1, 3, 1, 1), device=device).uniform_(0.96, 1.04).repeat(1, 1, 2, 1, 1)

    v_split = imgs_f.reshape(B, To, 2, 3, H, W)
    mean = v_split.mean(dim=(3, 4, 5), keepdim=True)
    imgs_f = ((v_split - mean) * contrast.unsqueeze(2) + mean).reshape(B, To, C, H, W)
    imgs_f = imgs_f * brightness * ch_gain

    if outline_aug_prob > 0.0:
        apply_mask = (
            (torch.rand((B, 1, 1, 1), device=device) < outline_aug_prob)
            .expand(B, To, 1, 1)
            .reshape(B * To, 1, 1, 1)
        )
        g_f = _apply_morph_outline(imgs[:, :, :3], imgs_f[:, :, :3], apply_mask)
        c_f = _apply_morph_outline(imgs[:, :, 3:], imgs_f[:, :, 3:], apply_mask)
        imgs_f = torch.cat([g_f, c_f], dim=2)

    imgs_f = imgs_f.clamp_(0.0, 1.0)
    if state_noise_std > 0.0:
        pos_noisy = (pos_clean + torch.randn_like(pos_clean) * state_noise_std).clamp_(0.0, 512.0)
    else:
        pos_noisy = pos_clean
    return imgs_f, pos_noisy, acts, mask
