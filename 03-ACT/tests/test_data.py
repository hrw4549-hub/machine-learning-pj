"""Behavior checks for data leakage, action timing and episode-tail masks."""
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from src.data import LiftDataset, inspect_dataset, make_stats, read_split


class LiftDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = self.root / "demo.hdf5"
        with h5py.File(self.path, "w") as f:
            for i in range(4):
                group = f.create_group(f"data/demo_{i}")
                action = np.repeat(np.arange(3, dtype=np.float32)[:, None], 7, axis=1) + i * 10
                group.create_dataset("actions", data=action)
                group.create_dataset("obs/robot0_joint_pos", data=action)
                group.create_dataset("obs/robot0_gripper_qpos", data=action[:, :2])
                for camera in ("agentview", "robot0_eye_in_hand"):
                    images = np.zeros((3, 128, 128, 3), dtype=np.uint8)
                    images[0, 0, 0] = [255, 127, 0]
                    group.create_dataset("obs/" + camera + "_image", data=images)
        for name, ids in {"train_20": [0], "train_50": [0, 1], "valid": [2], "test": [3]}.items():
            (self.root / (name + ".txt")).write_text("\n".join(f"demo_{i}" for i in ids))

    def tearDown(self):
        self.tmp.cleanup()

    def test_stats_use_only_requested_training_episodes(self):
        stats = make_stats(self.path, ["demo_0"])
        np.testing.assert_allclose(stats["state_mean"], np.ones(9))
        np.testing.assert_allclose(stats["action_mean"], np.ones(7))
        self.assertEqual(stats["train_demos"], ["demo_0"])

    def test_same_timestep_and_no_cross_episode_tail(self):
        stats = make_stats(self.path, ["demo_0", "demo_1"])
        ds = LiftDataset(self.path, ["demo_0", "demo_1"], stats, 4)
        self.assertEqual(len(ds), 6)
        sample = ds[2]
        self.assertEqual(sample["is_pad"].tolist(), [False, True, True, True])
        expected = (2 - np.array(stats["action_mean"])) / np.array(stats["action_std"])
        np.testing.assert_allclose(sample["actions"][0], expected, rtol=1e-6)
        np.testing.assert_array_equal(sample["actions"][1:], 0)
        self.assertEqual(ds[3]["is_pad"].tolist(), [False, False, False, True])
        self.assertEqual(ds[-1]["is_pad"].tolist(), [False, True, True, True])
        with self.assertRaises(IndexError):
            ds[6]

    def test_images_rgb_channel_order_and_no_flip(self):
        ds = LiftDataset(self.path, ["demo_0"], make_stats(self.path, ["demo_0"]), 2)
        value = ds[0]
        self.assertEqual(value["images"].shape, (2, 3, 128, 128))
        self.assertEqual(value["images"].dtype, np.float32)
        self.assertEqual(value["state"].shape, (9,))
        np.testing.assert_allclose(value["images"][0, :, 0, 0], [1, 127 / 255, 0])
        self.assertEqual(value["images"][0, :, -1, 0].sum(), 0)

    def test_splits_reject_leakage_and_duplicate_ids(self):
        self.assertTrue(inspect_dataset(self.path, self.root)["passed"])
        (self.root / "valid.txt").write_text("demo_1\n")
        with self.assertRaisesRegex(ValueError, "leakage"):
            inspect_dataset(self.path, self.root)
        (self.root / "valid.txt").write_text("demo_2\ndemo_2\n")
        with self.assertRaises(ValueError):
            read_split(self.root, "valid")

    def test_state_lengths_must_match_actions(self):
        with h5py.File(self.path, "a") as f:
            del f["data/demo_0/obs/robot0_joint_pos"]
            f.create_dataset("data/demo_0/obs/robot0_joint_pos", data=np.ones((2, 7)))
        with self.assertRaisesRegex(ValueError, "length"):
            make_stats(self.path, ["demo_0"])

    def test_normalization_floor_for_constant_channels(self):
        with h5py.File(self.path, "a") as f:
            f["data/demo_0/actions"][:] = 0
        stats = make_stats(self.path, ["demo_0"])
        np.testing.assert_allclose(stats["action_std"], 0.01)
        ds = LiftDataset(self.path, ["demo_0"], stats, 2)
        self.assertTrue(np.isfinite(ds[0]["actions"]).all())


if __name__ == "__main__":
    unittest.main()
