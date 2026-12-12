"""Closed-loop ACT inference with explicit episode reset and action validity."""
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .model import ACTModel


class ACTPolicy:
    """Load a locally produced training checkpoint and return environment actions.

    obs images must already match the training orientation: RGB uint8 HWC, i.e.
    flipud(sim.render) for the supplied handoff data. No additional flip/resize
    occurs here. The caller must reset this policy on every environment reset.
    """

    def __init__(self, checkpoint, device="cuda", execution_horizon=1,
                 temporal_ensemble=False, temporal_coeff=0.01):
        self.device = torch.device(device)
        # Checkpoints contain optimizer/RNG metadata; load only trusted local files.
        saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
        self.config = dict(saved["config"])
        self.stats = {key: np.asarray(saved["stats"][key], dtype=np.float32)
                      for key in ("state_mean", "state_std", "action_mean", "action_std")}
        if "state_keys" in saved["stats"] and saved["stats"]["state_keys"] != self.config["state_keys"]:
            raise ValueError("Checkpoint state normalization order differs from config")
        self.chunk_size = int(self.config["chunk_size"])
        self.action_dim = int(self.config["action_dim"])
        self.execution_horizon = int(execution_horizon)
        if not 1 <= self.execution_horizon <= self.chunk_size:
            raise ValueError("execution_horizon must lie in [1,chunk_size]")
        self.temporal_ensemble = bool(temporal_ensemble)
        self.temporal_coeff = float(temporal_coeff)
        if not np.isfinite(self.temporal_coeff):
            raise ValueError("temporal_coeff must be finite")
        if self.temporal_ensemble and self.execution_horizon != 1:
            raise ValueError("Temporal ensembling requires execution_horizon=1")
        for key, size in [("state_mean", self.config["state_dim"]),
                          ("state_std", self.config["state_dim"]),
                          ("action_mean", self.action_dim), ("action_std", self.action_dim)]:
            if key not in self.stats or self.stats[key].shape != (size,):
                raise ValueError(f"Checkpoint has missing or invalid {key}")
            if not np.isfinite(self.stats[key]).all():
                raise ValueError(f"Checkpoint {key} contains nonfinite values")
        if (self.stats["state_std"] <= 0).any() or (self.stats["action_std"] <= 0).any():
            raise ValueError("Normalization standard deviations must be positive")
        load_config = dict(self.config, pretrained_backbone=False)
        self.model = ACTModel(load_config)
        self.model.load_state_dict(saved["model"], strict=True)
        self.model.to(self.device).eval()
        self.action_low = np.broadcast_to(np.asarray(self.config.get("action_low", -1.0),
                                                     dtype=np.float32), (self.action_dim,))
        self.action_high = np.broadcast_to(np.asarray(self.config.get("action_high", 1.0),
                                                      dtype=np.float32), (self.action_dim,))
        if (self.action_low > self.action_high).any():
            raise ValueError("Invalid action clipping bounds")
        self.reset()

    def reset(self):
        self._time = 0
        self._action_queue = deque()
        self._history = deque(maxlen=self.chunk_size)

    def _inputs(self, obs):
        state = np.concatenate([np.asarray(obs[key], dtype=np.float32).reshape(-1)
                                for key in self.config["state_keys"]])
        if state.shape != (self.config["state_dim"],) or not np.isfinite(state).all():
            raise ValueError("Observation proprioception has incorrect shape or nonfinite values")
        state = (state - self.stats["state_mean"]) / self.stats["state_std"]
        images = []
        size = self.config.get("image_size")
        expected_hw = (size, size) if isinstance(size, int) else tuple(size) if size else None
        for camera in self.config["camera_names"]:
            frame = np.asarray(obs[camera + "_image"])
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
                raise ValueError(f"{camera}_image must be RGB uint8 HWC")
            if expected_hw is not None and frame.shape[:2] != expected_hw:
                raise ValueError(f"{camera}_image size must be {expected_hw}, got {frame.shape[:2]}")
            images.append(frame.transpose(2, 0, 1).astype(np.float32) / 255.0)
        return (torch.from_numpy(state).unsqueeze(0).to(self.device),
                torch.from_numpy(np.stack(images)).unsqueeze(0).to(self.device))

    @torch.inference_mode()
    def predict_action_chunk(self, obs):
        """Return [chunk_size,action_dim] in original environment coordinates."""
        state, images = self._inputs(obs)
        prediction = self.model(state, images)["pred_actions"][0].float().cpu().numpy()
        actions = prediction * self.stats["action_std"] + self.stats["action_mean"]
        if not np.isfinite(actions).all():
            raise FloatingPointError("Policy predicted nonfinite actions")
        return actions

    def _ensemble(self):
        # Membership and index bounds define validity; numeric zero is a valid action.
        candidates = np.zeros((len(self._history), self.action_dim), dtype=np.float32)
        valid = np.zeros(len(self._history), dtype=bool)
        for index, (start, chunk) in enumerate(self._history):
            offset = self._time - start
            if 0 <= offset < len(chunk):
                candidates[index] = chunk[offset]
                valid[index] = True
        if not valid.any():
            raise RuntimeError("No valid temporal-ensemble prediction")
        # Oldest prediction first: positive coefficient favors older predictions,
        # matching official ACT. Subtracting max protects exponentials from overflow.
        exponents = -self.temporal_coeff * np.arange(int(valid.sum()), dtype=np.float64)
        weights = np.exp(exponents - exponents.max())
        return (candidates[valid] * (weights / weights.sum())[:, None]).sum(axis=0)

    def select_action(self, obs):
        if self.temporal_ensemble:
            self._history.append((self._time, self.predict_action_chunk(obs)))
            action = self._ensemble()
        else:
            if not self._action_queue:
                self._action_queue.extend(self.predict_action_chunk(obs)[:self.execution_horizon])
            action = self._action_queue.popleft()
        self._time += 1
        return np.clip(action, self.action_low, self.action_high).astype(np.float32)
