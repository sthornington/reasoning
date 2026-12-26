import importlib.util
import unittest

from core_calibration import split_text
from core_fit import pick, recover


class Calibration(unittest.TestCase):
    def test_partitions(self):
        a, b, c = [set(split_text(s)) for s in ["fit", "dev", "test"]]
        self.assertFalse(a & b | b & c | a & c)
        self.assertEqual(len(c), 400)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class Fit(unittest.TestCase):
    def test_refit(self):
        import torch

        torch.manual_seed(107)
        x = torch.randn(256, 17)
        w = torch.randn(12, 17)
        x[:, 9:] = x[:, :8] * 0.5
        gram = x.T @ x
        keep = torch.arange(9)
        fit = recover(w, gram, keep, 0.1)
        self.assertLess(
            (x[:, :9] @ fit.T - x @ w.T).norm(),
            (x[:, :9] @ w[:, :9].T - x @ w.T).norm() / 5,
        )
        self.assertTrue(torch.equal(w, recover(w, gram, torch.arange(17), 0.1)))
        self.assertTrue(torch.equal(recover(w, gram, keep, None), w[:, keep]))

    def test_energy_selection(self):
        import torch

        w = torch.tensor([[1.0, 2.0, 3.0]])
        gram = torch.diag(torch.tensor([5.0, 0.1, 1.0]))
        self.assertEqual(pick(w, gram, 2, "energy", 0).tolist(), [0, 2])
