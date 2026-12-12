"""Unit verification for src/data.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import (
    FastInRamDataset, PushTSequenceDataset, build_stationary_hold_dataset,
    load_pusht_bundle, sample_fast_mixed_batch, sample_mixed_batch,
)


def main() -> None:
    bundle = load_pusht_bundle(include_human=True, pred_horizon=16)
    s = bundle.manifest_summary
    assert s["public_train_episodes"] == 166
    assert s["public_valid_episodes"] == 20
    assert s["public_test_episodes"] == 20
    assert s["public_train_windows"] == 20856, f"Got {s['public_train_windows']}"
    assert s["public_valid_windows"] == 2262, f"Got {s['public_valid_windows']}"
    assert s["human_episodes"] == 10
    assert s["human_windows"] == 2047, f"Got {s['human_windows']}"

    train_ids = set(s["train_ids"])
    valid_ids = set(s["valid_ids"])
    test_ids = set(s["test_ids"])
    assert not (train_ids & valid_ids)
    assert not (train_ids & test_ids)
    assert not (valid_ids & test_ids)

    pub_ds = PushTSequenceDataset(bundle.public_train, obs_horizon=2, pred_horizon=16, train=True, seed=11)
    hum_ds = PushTSequenceDataset(bundle.human_train, obs_horizon=2, pred_horizon=16, train=True, seed=11)
    val_ds = PushTSequenceDataset(bundle.public_valid, obs_horizon=2, pred_horizon=16, train=False, seed=11)

    assert len(pub_ds) == 20856
    assert len(hum_ds) == 2047
    assert len(val_ds) == 2262

    gen = torch.Generator().manual_seed(42)
    batch, h_cnt = sample_mixed_batch(pub_ds, hum_ds, 64, 0.20, gen)
    assert batch["images"].shape == (64, 2, 3, 96, 96)
    assert batch["agent_pos"].shape == (64, 2, 2)
    assert batch["actions"].shape == (64, 16, 2)
    assert batch["action_valid_mask"].shape == (64, 16)
    assert torch.isfinite(batch["images"]).all()
    assert torch.isfinite(batch["agent_pos"]).all()
    assert torch.isfinite(batch["actions"]).all()
    assert float(batch["images"].min()) >= 0.0 and float(batch["images"].max()) <= 1.0

    # Check non-crossing boundary at t=0 of first valid episode
    v0 = val_ds[0]
    assert torch.equal(v0["images"][0], v0["images"][1]), "t=0 obs history must repeat frame 0"
    assert torch.equal(v0["agent_pos"][0], v0["agent_pos"][1]), "t=0 state history must repeat pos 0"

    # Verify stationary-hold generation + high-coverage oversampling
    pub_fast = FastInRamDataset(bundle.public_train, obs_horizon=2, pred_horizon=16)
    hum_fast = FastInRamDataset(bundle.human_train, obs_horizon=2, pred_horizon=16)
    assert hum_fast.high_cov_indices is not None and len(hum_fast.high_cov_indices) > 500
    hold_ds = build_stationary_hold_dataset(
        bundle.human_train, num_samples=2000, obs_horizon=2, pred_horizon=16,
        seed=42000, cache_path=Path(__file__).resolve().parents[1] / "runs" / "stationary_hold_cache.npz",
    )
    assert len(hold_ds) >= 2000
    assert torch.allclose(hold_ds.actions[:, 0, :], hold_ds.agent_pos[:, -1, :])
    imgs_b, pos_n, pos_c, acts_b, mask_b = sample_fast_mixed_batch(
        pub_fast, hum_fast, 64, 0.20, gen, torch.device("cpu"),
        hold_ds=hold_ds, hold_fraction=0.12, high_cov_human_prob=0.50,
    )
    assert imgs_b.shape == (64, 2, 3, 96, 96) and acts_b.shape == (64, 16, 2)

    print(json.dumps({
        "status": "PASS",
        "summary": {k: v for k, v in s.items() if k not in ("train_ids", "valid_ids", "test_ids")},
        "human_high_cov_windows": int(len(hum_fast.high_cov_indices)),
        "stationary_hold_windows": len(hold_ds),
        "sample_human_count_in_64": h_cnt,
    }, indent=2))


if __name__ == "__main__":
    main()
