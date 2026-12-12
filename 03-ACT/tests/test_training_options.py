import unittest
import torch
from src.training_options import augment_images, learning_rate_factor, validate_resume_config


class TrainingOptionsTests(unittest.TestCase):
    def test_resume_rejects_removed_or_changed_behavior(self):
        saved = dict(seed=42, steps=4, image_shift_pixels=4, lr_schedule='cosine')
        validate_resume_config(saved, dict(saved, steps=8))
        with self.assertRaises(ValueError):
            validate_resume_config(saved, {k:v for k,v in saved.items() if k != 'image_shift_pixels'})
        with self.assertRaises(ValueError):
            validate_resume_config(saved, dict(saved, seed=43))

    def test_shift_uses_saved_rng_and_preserves_channel_alignment(self):
        image = torch.arange(8*8).reshape(1,1,1,8,8).float().expand(2,2,3,8,8).clone()
        rng = torch.get_rng_state()
        first = augment_images(image, 2)
        torch.set_rng_state(rng)
        second = augment_images(image, 2)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first[:,:,0], first[:,:,1]))
        self.assertEqual(first.shape, image.shape)
        self.assertGreaterEqual(first.min(), image.min())
        self.assertLessEqual(first.max(), image.max())

    def test_baseline_no_augmentation_and_constant_lr(self):
        image = torch.rand(2,2,3,8,8)
        self.assertIs(augment_images(image, 0), image)
        self.assertEqual(learning_rate_factor(300, {}), 1.)

    def test_cosine_schedule_has_explicit_fixed_horizon(self):
        config = dict(lr_schedule='cosine', schedule_steps=100, warmup_steps=10, min_lr_ratio=.1)
        self.assertAlmostEqual(learning_rate_factor(1, config), .1)
        self.assertAlmostEqual(learning_rate_factor(10, config), 1.)
        self.assertAlmostEqual(learning_rate_factor(100, config), .1)
        self.assertAlmostEqual(learning_rate_factor(200, config), .1)


if __name__ == '__main__':
    unittest.main()
