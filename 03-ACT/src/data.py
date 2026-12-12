"""Episode-isolated Lift chunks; observation[t] predicts action[t:t+K].

Arrays are kept as NumPy in RAM. PyTorch DataLoader's default collator converts
the returned arrays to tensors, so dataset auditing does not require PyTorch.
"""
from bisect import bisect_right
from pathlib import Path

import h5py
import numpy as np

DEFAULT_STATE_KEYS = ("robot0_joint_pos", "robot0_gripper_qpos")
DEFAULT_CAMERAS = ("agentview", "robot0_eye_in_hand")


def read_split(split_dir, name):
    """Read explicit episode IDs, retaining their frozen order."""
    path = Path(split_dir) / (name + ".txt")
    demos = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
             if line.strip()]
    if not demos or len(set(demos)) != len(demos):
        raise ValueError(f"Empty split or duplicate episode IDs: {path}")
    return demos


def _read_numeric(group, state_keys):
    actions = np.asarray(group["actions"], dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 7 or len(actions) == 0:
        raise ValueError(f"{group.name}: expected nonempty [T,7] actions")
    pieces = []
    for key in state_keys:
        value = np.asarray(group["obs"][key], dtype=np.float32)
        if value.ndim != 2 or len(value) != len(actions):
            raise ValueError(f"{group.name}/obs/{key}: inconsistent state length/shape")
        pieces.append(value)
    if not pieces:
        raise ValueError("state_keys must not be empty")
    state = np.concatenate(pieces, axis=1)
    if not np.isfinite(actions).all() or not np.isfinite(state).all():
        raise ValueError(f"{group.name}: nonfinite state/action")
    return state, actions


def _check_ids(demos):
    if not demos or len(set(demos)) != len(demos):
        raise ValueError("Expected nonempty, unique episode IDs")


def make_stats(hdf5_path, demos, state_keys=DEFAULT_STATE_KEYS):
    """Fit population mean/std ONLY on the supplied training episode IDs.

    No masks or validation data are implicitly added. Recorded episode IDs make
    the provenance of normalization inspectable in every checkpoint.
    """
    _check_ids(demos)
    states, actions = [], []
    with h5py.File(hdf5_path, "r") as handle:
        for demo in demos:
            state, action = _read_numeric(handle["data"][demo], state_keys)
            states.append(state)
            actions.append(action)
    result = {"train_demos": list(demos), "state_keys": list(state_keys),
              "std_floor": 0.01}
    for name, values in (("state", states), ("action", actions)):
        values = np.concatenate(values).astype(np.float64)
        result[name + "_mean"] = values.mean(axis=0).tolist()
        result[name + "_std"] = np.maximum(values.std(axis=0), 0.01).tolist()
    return result


def inspect_dataset(hdf5_path, split_dir, state_keys=DEFAULT_STATE_KEYS,
                    camera_names=DEFAULT_CAMERAS):
    """Fail on split leakage, malformed numeric arrays, or image schema errors."""
    splits = {key: read_split(split_dir, key)
              for key in ("train_20", "train_50", "valid", "test")}
    if not set(splits["train_20"]) <= set(splits["train_50"]):
        raise ValueError("train_20 must be a subset of train_50")
    for a, b in (("train_50", "valid"), ("train_50", "test"), ("valid", "test")):
        if set(splits[a]) & set(splits[b]):
            raise ValueError(f"Split leakage: {a} overlaps {b}")
    counts = {}
    with h5py.File(hdf5_path, "r") as handle:
        lengths = {}
        for demo in sorted(set().union(*map(set, splits.values()))):
            group = handle["data"][demo]
            state, actions = _read_numeric(group, state_keys)
            n = len(actions)
            for camera in camera_names:
                images = group["obs"][camera + "_image"]
                if images.shape != (n, 128, 128, 3) or images.dtype != np.uint8:
                    raise ValueError(f"{demo}/{camera}: expected RGB uint8 [T,128,128,3]")
            lengths[demo] = n
        for key, demos in splits.items():
            if "mask" in handle and key in handle["mask"]:
                embedded = [x.decode() if isinstance(x, bytes) else str(x)
                            for x in handle["mask"][key][:]]
                if embedded != demos:
                    raise ValueError(f"HDF5 mask differs from split file: {key}")
            counts[key] = {"episodes": len(demos), "steps": sum(lengths[d] for d in demos)}
    return {"passed": True, "splits": counts, "state_keys": list(state_keys),
            "state_dim": state.shape[1], "action_dim": 7,
            "camera_names": list(camera_names), "image_shape": [128, 128, 3]}


class LiftDataset:
    """Map-style dataset of every frame in the explicitly selected episodes.

    Short tail chunks are zero-padded AFTER normalization and excluded by is_pad.
    No chunk crosses an episode boundary. Images already have the upright RGB
    convention from the supplied renderer; no extra vertical flip is applied.
    """

    def __init__(self, hdf5_path, demos, stats, chunk_size,
                 camera_names=DEFAULT_CAMERAS, state_keys=DEFAULT_STATE_KEYS):
        _check_ids(demos)
        if not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if not camera_names:
            raise ValueError("camera_names must not be empty")
        if "state_keys" in stats and list(state_keys) != stats["state_keys"]:
            raise ValueError("state_keys order differs from fitted normalization")
        self.demos = list(demos)
        self.chunk_size = chunk_size
        self.camera_names = list(camera_names)
        self.state_keys = list(state_keys)
        self.episodes = []
        self.offsets = [0]
        mean_s, std_s, mean_a, std_a = [np.asarray(stats[k], dtype=np.float32)
            for k in ("state_mean", "state_std", "action_mean", "action_std")]
        for value in (mean_s, std_s, mean_a, std_a):
            if value.ndim != 1 or not np.isfinite(value).all():
                raise ValueError("Normalization arrays must be finite vectors")
        if np.any(std_s < 0.01) or np.any(std_a < 0.01):
            raise ValueError("Normalization std must be at least 0.01")
        with h5py.File(hdf5_path, "r") as handle:
            for demo in self.demos:
                group = handle["data"][demo]
                state, actions = _read_numeric(group, state_keys)
                if mean_s.shape != (state.shape[1],) or std_s.shape != mean_s.shape:
                    raise ValueError("State normalization dimension mismatch")
                if mean_a.shape != (7,) or std_a.shape != (7,):
                    raise ValueError("Action normalization dimension mismatch")
                images = []
                for camera in camera_names:
                    array = np.asarray(group["obs"][camera + "_image"])
                    if array.shape != (len(actions), 128, 128, 3) or array.dtype != np.uint8:
                        raise ValueError(f"{demo}/{camera}: expected RGB uint8 [T,128,128,3]")
                    images.append(array)
                self.episodes.append({"state": (state - mean_s) / std_s,
                                      "actions": (actions - mean_a) / std_a,
                                      "images": images})
                self.offsets.append(self.offsets[-1] + len(actions))

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        episode_index = bisect_right(self.offsets, index) - 1
        episode = self.episodes[episode_index]
        t = index - self.offsets[episode_index]
        count = min(self.chunk_size, len(episode["actions"]) - t)
        actions = np.zeros((self.chunk_size, 7), dtype=np.float32)
        actions[:count] = episode["actions"][t:t + count]
        is_pad = np.arange(self.chunk_size) >= count
        images = np.stack([image[t].transpose(2, 0, 1) for image in episode["images"]])
        return {"state": episode["state"][t].copy(),
                "images": images.astype(np.float32) / 255.0,
                "actions": actions, "is_pad": is_pad}
