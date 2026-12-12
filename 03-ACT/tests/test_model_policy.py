"""Model adaptation and inference-state regression tests; no download required."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.model import ACTModel
from src.policy import ACTPolicy


class ModelPolicyTests(unittest.TestCase):
    def test_distinct_state_action_dimensions_and_backward(self):
        torch.manual_seed(17)
        config = dict(state_dim=9, action_dim=7, camera_names=["agentview"],
                      state_keys=["robot0_joint_pos", "robot0_gripper_qpos"], image_size=32,
                      hidden_dim=32, dim_feedforward=64, enc_layers=1,
                      dec_layers=2, nheads=4, chunk_size=3, dropout=0.0,
                      pretrained_backbone=False)
        model = ACTModel(config)
        state = torch.randn(2, 9)
        images = torch.rand(2, 1, 3, 32, 32)
        actions = torch.randn(2, 3, 7)
        mask = torch.tensor([[False, False, True], [False, False, False]])
        result = model(state, images, actions, mask)
        self.assertEqual(result["pred_actions"].shape, (2, 3, 7))
        self.assertEqual(result["mu"].shape, (2, 32))
        loss = result["pred_actions"].square().mean() + result["mu"].square().mean()
        loss.backward()
        # Both configured decoder layers must participate (upstream's [0] bug).
        for layer in model.model.transformer.decoder.layers:
            self.assertIsNotNone(layer.self_attn.in_proj_weight.grad)
        model.eval()
        with torch.no_grad():
            prior = model(state, images)
        self.assertIsNone(prior["mu"])
        self.assertTrue(torch.isfinite(prior["pred_actions"]).all())
        # Training stats include string metadata, which must not be cast to float.
        stats = dict(state_mean=[0.0] * 9, state_std=[1.0] * 9,
                     action_mean=[0.0] * 7, action_std=[1.0] * 7,
                     state_keys=config["state_keys"], train_demos=["demo_0"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "check.pt"
            torch.save(dict(model=model.state_dict(), config=config, stats=stats), path)
            policy = ACTPolicy(path, device="cpu")
            obs = dict(robot0_joint_pos=np.zeros(7), robot0_gripper_qpos=np.zeros(2),
                       agentview_image=np.zeros((32, 32, 3), dtype=np.uint8))
            action = policy.select_action(obs)
            self.assertEqual(action.shape, (7,))
            self.assertTrue(np.isfinite(action).all())

    def test_zero_actions_are_valid_and_reset_clears_state(self):
        policy = ACTPolicy.__new__(ACTPolicy)
        policy.chunk_size, policy.action_dim = 3, 7
        policy.temporal_ensemble, policy.temporal_coeff = True, 0.0
        policy.action_low, policy.action_high = -1.0, 1.0
        policy.reset()
        values = iter([np.zeros((3, 7), np.float32), np.ones((3, 7), np.float32)])
        policy.predict_action_chunk = lambda obs: next(values)
        np.testing.assert_array_equal(policy.select_action({}), np.zeros(7))
        np.testing.assert_allclose(policy.select_action({}), np.full(7, 0.5))
        policy._action_queue.append(np.ones(7))
        policy.reset()
        self.assertEqual(policy._time, 0)
        self.assertFalse(policy._action_queue)
        self.assertFalse(policy._history)


if __name__ == "__main__":
    unittest.main()
