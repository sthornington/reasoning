import itertools
import unittest

import dense_write_trial as study

fit, pack = study.fit, study.pack


class TestScale(unittest.TestCase):
    def test_forward_difference(self):
        import numpy as np

        rng = np.random.default_rng(73565)
        x = rng.normal(size=(12, 8))
        d = rng.normal(size=(12, 3, 8))
        d[:, :, 1] = 0
        gain = rng.uniform(0.25, 2, size=8)
        idx = np.array([0, 2, 4, 5])
        dots = np.einsum("ij,ikj->ik", x, d)
        j = fit.tangent(x, gain, dots, d[:, :, idx], idx)
        eps = 1e-5
        for k in range(3):
            finite = (
                fit.norm(x + eps * d[:, k], gain) - fit.norm(x - eps * d[:, k], gain)
            ) / (2 * eps)
            np.testing.assert_allclose(j[:, k], finite[:, idx], atol=1e-8)

    def test_cumulative_loss(self):
        import numpy as np

        rng = np.random.default_rng(7230)
        d = rng.normal(size=(11, 6, 8))
        change = rng.normal(size=6) * 0.05
        y = rng.normal(size=d.shape)
        for z in (y, y[:, -1:]):
            a, b = fit.quadratic(d, z)
            applied = np.cumsum(d * change[None, :, None], axis=1)
            ratios = np.sum((z - applied[:, -z.shape[1] :]) ** 2, axis=(0, 2)) / np.sum(
                z * z, axis=(0, 2)
            )
            self.assertAlmostEqual(
                ratios.mean() - 1, change @ a @ change - 2 * b @ change
            )

    def test_robust(self):
        import numpy as np

        loss, z = fit.solve(
            [(np.eye(2), np.array([0.1, 0.3])), (np.eye(2), np.array([0.2, 0.4]))]
        )
        self.assertLess(loss, 0)
        self.assertTrue(np.all((z > 0) & (z <= 0.25)))

    def test_indices(self):
        self.assertIsNone(pack.index("blk.0.attn_output.weight"))
        self.assertEqual(pack.index("blk.0.ffn_down.weight"), 0)
        self.assertEqual(pack.index("blk.25.attn_output.weight"), 49)
        self.assertEqual(pack.index("blk.25.ffn_down.weight.lora_b"), 50)
        self.assertIsNone(pack.index("blk.16.ffn_down.weight.lora_a"))
        self.assertIsNone(pack.index("blk.25.ffn_gate.weight"))

    def test_scales_only(self):
        import numpy as np

        for kind, span, sl in ((12, 144, slice(0, 4)), (11, 110, slice(-2, None))):
            raw = np.full((4, 2, span), 23, dtype="uint8")
            raw[:, :, sl].view("<f2")[:] = 0.25
            expected = raw.copy()
            expected[:, :, sl].view("<f2")[[0, 2, 3]] = 0.3125
            z = pack.update(raw.reshape(4, -1), kind, 1.25, np.array([0, 2, 3]))
            np.testing.assert_array_equal(z.reshape(raw.shape), expected)
            self.assertFalse(np.array_equal(raw, expected))
        with self.assertRaises(ValueError):
            pack.update(raw, 11, 0.2, [1])

    def test_adapters(self):
        import numpy as np

        old = np.ones((16, 4), dtype="<f2")
        now = pack.update(old, 1, 0.75, [0, 5])
        self.assertEqual(float(now.sum()), 62.0)
        self.assertEqual(float(old.sum()), 64.0)

    def test_promote(self):
        values = {fit.FIT: [0.1] * 8, fit.MEAN: [0.01] * 8, fit.ROLL: [0] * 8}
        stats = {
            study.RESET: [45, 44, 47, 52, 55, 0, 0],
            fit.FIT: [45, 44, 47, 53, 57, 0, 2],
        }
        self.assertTrue(study.passes(values, stats))
        values[fit.FIT][7] = 0
        self.assertFalse(study.passes(values, stats))
        values[fit.FIT][7] = 0.1
        stats[fit.FIT][5] = 1
        self.assertFalse(study.passes(values, stats))
        stats[fit.FIT][5] = 0
        stats[fit.FIT][1] -= 1
        self.assertFalse(study.passes(values, stats))

    def test_order(self):
        jobs = list(study.jobs())
        self.assertEqual(len(jobs), 7)
        for a, b in itertools.pairwise(jobs):
            self.assertIn(a.marker, b.requires)
        self.assertTrue(all("memory_watch.py" in x.command for x in jobs[2:-1]))
        self.assertEqual(jobs[-2].key, "write-trace-restore")
