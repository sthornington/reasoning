import unittest

import residual_lora as r


class Regression(unittest.TestCase):
    def test_ridge(self):
        import torch

        gen = torch.Generator().manual_seed(58321)
        for m, n in ((41, 17), (12, 37)):
            x = torch.randn(m, n, dtype=torch.float64, generator=gen)
            x[:, -1] = 0
            y = torch.randn(m, 7, dtype=x.dtype, generator=gen)
            a, b = r.factors(x, y, 3, 0.05)
            diag = x.square().sum(0)
            penalty = torch.diag(0.05 * diag.clamp_min(0.01 * diag.mean()))
            exact = torch.linalg.solve(x.T @ x + penalty, x.T @ y)
            _, q = torch.linalg.eigh(y.T @ x @ exact)
            target = exact @ q[:, -3:] @ q[:, -3:].T
            torch.testing.assert_close(a.T @ b.T, target)
            self.assertEqual(int(torch.count_nonzero(a[:, -1])), 0)
            self.assertRaises(ValueError, r.factors, x, y, 0, 0.05)
            self.assertRaises(ValueError, r.factors, x, y, 3, 0)
