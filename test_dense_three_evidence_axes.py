import unittest
from io import BytesIO

import numpy as np

import dense_three_evidence_axes as a

d = a.depth


class EvidenceTests(unittest.TestCase):
    def test_residual_taps(self):
        src = d.program(d.old.probe.runner.LOGIC)
        self.assertIn("head.layers[i]", src)
        self.assertLess(
            src.index("ggml_backend_tensor_get(t,x.data()"),
            src.index("if(address || query)"),
        )
        self.assertIn("check(bridge.count==15", src)
        samples = np.arange(d.STRIDE // 2, dtype="<f4").reshape(2, -1)
        ref = samples[:, -d.FINAL :].tobytes()
        d.compare(BytesIO(samples.tobytes()), BytesIO(ref), 2)
        for data in [ref[:-1], ref[::-1]]:
            with self.assertRaises(ValueError):
                d.compare(BytesIO(samples.tobytes()), BytesIO(data), 2)

    def test_factor_split(self):
        fit, val = a.split()
        self.assertEqual((len(fit), len(val)), (768, 128))
        self.assertFalse(set(fit // 96) & set(val // 96))
        self.assertFalse(set((fit // 8) % 12) & set((val // 8) % 12))
        self.assertTrue(np.all(val < d.TRAIN))
        for batch in (fit, val):
            np.testing.assert_array_equal(a.signs(len(batch)), a.signs(d.TRAIN)[batch])

    def test_contrasts(self):
        scores = np.random.default_rng(2026).normal(size=(32, 4))
        t = a.targets(scores)
        np.testing.assert_allclose(t[:, 5:], np.roll(t[:, 3:5], 8, axis=0))
        np.testing.assert_allclose(t[:, 3], -t[np.arange(32) ^ 4, 3])
        np.testing.assert_allclose(t[:, 4], -t[np.arange(32) ^ 2, 4])
        np.testing.assert_allclose(t[:, 4], t[np.arange(32) ^ 4, 4])
        np.testing.assert_allclose((t**2).mean(0), 1)
        np.testing.assert_allclose(a.targets(scores + scores[:, 0:1]), t)
        with self.assertRaises(ValueError):
            a.targets(np.zeros((16, 4)))
        with self.assertRaises(ValueError):
            a.targets(scores[:-1])

    def test_choices_and_pairs(self):
        y = a.signs(8)
        self.assertEqual(a.metrics(y), [[8, 4, 4]] * 3)
        self.assertEqual(a.metrics(y + 5), [[4, 4, 0]] * 3)
        self.assertEqual(a.actions(y[:, :2]), [4, 2, 2, 8, 6, 6, 1, 0, 4])
        self.assertEqual(a.actions(-y[:, :2])[3], 0)
        held = a.signs(d.HELD)[:, :2]
        self.assertEqual([s[3] for s in a.evaluate(np.vstack((-held, held)))], [384, 0])

    def test_site_lock_and_affine_fit(self):
        v = [[[0, 0, 0], [0, 0, 0], [0, 0, 0]] for j in a.SITES]
        v[10][0] = [12, 7, 5]
        v[9][0] = [12, 8, 4]
        v[0][1] = [9, 6, 3]
        v[3][1] = [9, 7, 3]
        self.assertEqual(a.choose(v), [10, 0])
        x = np.random.default_rng(5).normal(size=(24, 10))
        y = a.signs(24)
        rows = a.estimate(x, y)
        np.testing.assert_allclose(
            a.project(x, rows), a.project(x + 2, a.estimate(x + 2, y)), atol=1e-6
        )
        np.testing.assert_allclose(a.project(x, rows).mean(axis=0), 0, atol=1e-7)
        self.assertEqual(rows.dtype, np.dtype("<f4"))

    def test_replication(self):
        self.assertIn(a.marker(a.CUTS[0]), a.job(a.CUTS[1]).requires)
        self.assertNotIn(a.marker(a.CUTS[0]), a.job(a.CUTS[0]).requires)
        for c in a.CUTS:
            self.assertIn(d.marker(c), a.job(c).requires)
            self.assertIn(d.native.BUILD, d.job(c).requires)
            self.assertNotEqual(d.marker(c), a.marker(c))
