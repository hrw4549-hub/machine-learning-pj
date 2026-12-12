import unittest

import torch
from src.train import masked_l1


class MaskedLossTests(unittest.TestCase):
    def test_padding_does_not_dilute_error_or_gradient(self):
        pred = torch.tensor([[[2., 2.], [100., 100.]]], requires_grad=True)
        value = masked_l1(pred, torch.zeros_like(pred), torch.tensor([[False, True]]))
        self.assertEqual(value.item(), 2.)
        value.backward()
        torch.testing.assert_close(pred.grad, torch.tensor([[[.5, .5], [0., 0.]]]))

    def test_all_padding_rejected(self):
        with self.assertRaises(ValueError):
            masked_l1(torch.zeros(1, 2, 7), torch.zeros(1, 2, 7), torch.ones(1, 2, dtype=torch.bool))


if __name__ == '__main__':
    unittest.main()
