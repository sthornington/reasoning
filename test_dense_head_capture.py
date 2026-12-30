import unittest

import dense_head_capture as c


class Merging(unittest.TestCase):
    def test_gram(self):
        import torch

        torch.manual_seed(42031)
        x = torch.randn(2, 9, 4, 7, dtype=torch.float64)
        o = torch.randn(2, 24, 4, 7, dtype=torch.float64)
        v = torch.einsum("gnih,gdjh->gijnd", x, o).reshape(2, 16, -1)
        self.assertTrue(torch.allclose(c.gram(x, o), v @ v.transpose(1, 2)))
        self.assertEqual(c.contrasts(x[:, :8], True).shape, (2, 4, 4, 7))
        self.assertTrue(
            torch.equal(c.contrasts(x[:, :8], True)[:, 1], x[:, 0] - x[:, 4])
        )

    def test_direct_solution(self):
        import numpy as np

        rng = np.random.default_rng(59)
        x = rng.normal(size=(4, 24, 7))
        x[3] = 0.4 * x[0] + 0.6 * x[1]
        x[2] = x[0] - x[1]
        w = rng.normal(size=(4, 35, 7))
        feats = np.einsum("inh,jdh->ijnd", x, w).reshape(16, -1)
        gram = feats @ feats.T
        err, mix = c.fit(gram, (0, 1))
        np.testing.assert_allclose(mix, [[1, 0, 1, 0.4], [0, 1, -1, 0.6]], rtol=1e-5)
        self.assertLess(err, 0.004)
        arr = np.broadcast_to(gram, c.SHAPE).copy()
        arms = c.choices(arr[:, 0])
        errors = {k: c.losses(arr, p).mean() for k, p in arms.items()}
        self.assertLess(errors[c.MERGE], errors[c.DROP])
        self.assertRaises(ValueError, c.choices, arr)
        self.assertEqual(c.choices(arr[:, 0]), arms)

    def test_sizes(self):
        import torch

        x = torch.randn(768, 4096)
        w = torch.randn(3072, 4096)
        self.assertEqual(c.moments(x, w).shape, c.SHAPE[1:])

    def test_output_collapse(self):
        import numpy as np

        import dense_head_pack as p

        rng = np.random.default_rng(12)
        plan = [([0, 3], [[1, 0.4, -0.1, 0], [0, -0.2, 0.7, 1]])] * 8
        h = rng.normal(size=(7, 8, 2, 16))
        weights = rng.normal(size=(29, 8, 4, 16))
        actual = p.folded(weights, plan)
        expanded = np.einsum("ngid,gij->ngjd", h, [mix for _, mix in plan])
        np.testing.assert_allclose(
            h.reshape(7, -1) @ actual.T,
            expanded.reshape(7, -1) @ weights.reshape(29, -1).T,
            atol=1e-5,
        )
        q = rng.integers(256, size=(32, 128, 37), dtype="u1")
        out = p.selected(q, plan)
        self.assertTrue(np.array_equal(out[::2], q[::4]))
        self.assertTrue(np.array_equal(out[1::2], q[3::4]))
        self.assertEqual(p.REDUCTION, 184025088)
