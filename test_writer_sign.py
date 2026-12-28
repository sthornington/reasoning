"""Check the signs, sizes, and ranking of changes across training teachers."""

import unittest

import numpy as np

import writer_sign as s


class Signs(unittest.TestCase):
    def test_shared_and_mirrored(self):
        # Mutually orthogonal common and signed changes. The local fit is the origin.
        def matrix(scale):
            x = np.array(
                [
                    [3, scale],
                    [3, 0],
                    [3, -scale],
                    [3, 2 * scale],
                    [3, 0],
                    [3, -2 * scale],
                ]
            )
            return (x @ x.T).tolist()

        data = matrix(1)
        a, b, x, y = s.metrics(data, 0)
        self.assertAlmostEqual(a, 0.8)
        self.assertAlmostEqual(b, -1)
        self.assertEqual((x, y), (1, 9))
        self.assertAlmostEqual(s.summarize([data], 0)[2], 1 / 3)
        top, cos, hi, low, last = s.transport(
            [matrix(i) for i in [3, 1, 4, 2]], count=2
        )
        self.assertEqual(top, [2, 0])
        self.assertEqual(cos, 1)
        self.assertAlmostEqual(hi, 25 / 30)
        self.assertAlmostEqual(low, 5 / 30)
        self.assertAlmostEqual(last, 20 / 30)

    def test_packed_cross_products(self):
        import bit_tensors

        gguf = bit_tensors.library()
        kind = gguf.GGMLQuantizationType.Q3_K
        rng = np.random.default_rng(412)
        codes = rng.integers(0, 256, (4101, 110), dtype="u1")
        weights = []
        arrays = []
        for _ in range(7):
            v = codes.copy()
            v[:, 108:].view("<f2")[:, 0] = rng.uniform(-0.03, 0.03, len(v))
            arrays.append(v)
            weights.append(gguf.dequantize(v, kind).reshape(-1).astype("f8"))
        x = np.array([v - weights[0] for v in weights[1:]])
        result = s.g.gram(gguf, arrays, kind)
        np.testing.assert_allclose(result, x @ x.T, rtol=1e-8)

    def test_schedule(self):
        import campaign

        plan = list(campaign.plan())
        for n in s.t.WIDTHS:
            one, two = (s.job(n, b) for b in (False, True))
            self.assertLess(plan.index(s.e.d.job(n)), plan.index(one))
            self.assertLess(plan.index(one), plan.index(two))
            self.assertLess(plan.index(s.e.y.job(n)), plan.index(two))
            self.assertIn(one.marker, two.requires)
