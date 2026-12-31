import unittest

import dense_stream_blend_report as r

t, b = r.trial, r.b
pack = t.pack


class BlendTests(unittest.TestCase):
    def test_projected_gain_matches_tied_readout(self):
        import numpy as np

        rng = np.random.default_rng(101)
        x = rng.normal(size=(60, 12))
        g = b.moment(x, np.ones(len(x)))
        gain = rng.normal(size=12)
        U, values = b.rotate(g, gain)
        b.validate(U, values, gain)
        table = rng.normal(size=(30, 12))
        original = (x @ U @ U.T) * gain
        np.testing.assert_allclose(
            original @ U @ U.T @ table.T, (x @ U * values) @ (table @ U).T, atol=1e-9
        )
        with self.assertRaises(ValueError):
            b.validate(U, values + 1, gain)
        self.assertAlmostEqual(g.trace(), 1.0)

    def test_weighted_rows(self):
        import numpy as np

        w, v = b.drift_weights(np.arange(100), np.random.default_rng(5))
        self.assertEqual(sorted(w.tolist()), sorted(v.tolist()))
        self.assertTrue(np.all(w[50:] == 2) and np.all(w[:50] == 1))
        self.assertFalse(np.array_equal(w, v))
        with self.assertRaises(ValueError):
            b.drift_weights(np.array([1, -1]), np.random.default_rng(0))

    def test_fit_guard(self):
        import numpy as np

        with self.assertRaises(ValueError):
            b.covariances(np.zeros((768, 2)), {}, 0.01)

    def test_untouched_blocks(self):
        import numpy as np

        before = np.arange(24 * 3).reshape(24, 3)
        after = before[:-2].copy()
        after[8:10] += 1
        self.assertTrue(pack.unchanged(before, after, 0))
        self.assertTrue(pack.unchanged(before.T, after.T, 1))
        after[10, 1] += 1
        self.assertFalse(pack.unchanged(before, after, 0))

    def test_common_indices(self):
        import numpy as np

        mix, safe = b.indices()
        self.assertEqual(len(mix), 512)
        v = np.arange(3072, dtype="f")
        target = r.common(v, (4, 11))
        self.assertEqual(target.tolist(), safe.tolist())
        for omitted, remaining in ((4, 10), (11, 4)):
            cut = b.p.keep(v, 0, omitted)
            self.assertEqual(r.common(cut, (remaining,)), target)

    def test_view_matches_codes(self):
        import numpy as np

        v = np.random.default_rng(13).normal(size=(256, 2))
        for j, gold in enumerate(b.plan.codes.views(v)[4:]):
            np.testing.assert_array_equal([v[i] - v[k] for i, k in r.pairs(j)], gold)
        self.assertEqual(r.ratios(v, v), [0] * 4)
        self.assertEqual(r.ratios(v, 2 * v), [1] * 4)

    def test_thresholds(self):
        measurements = {
            b.PAIR: (200, [1] * 4),
            b.PERM: (198, [2] * 4),
            b.DRIFT: (201, [0.9] * 4),
        }
        self.assertTrue(r.test_weighting(measurements))
        measurements[b.DRIFT][1][-1] = 1
        self.assertFalse(r.test_weighting(measurements))
        old = {"reading": {0, 1}}
        self.assertFalse(
            r.passes({"search": set(range(104)), "reading": {0, 2, 3}}, old)
        )
        self.assertFalse(r.passes({"search": set(range(103)), **old}, old))
        self.assertTrue(r.passes({"search": set(range(104)), **old}, old))

    def test_unique_jobs_and_rollback(self):
        jobs = list(t.joblist())
        self.assertEqual(len(jobs), 22)
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        self.assertEqual(jobs[-1].marker, t.tap(t.RESTORE))
        for a, prev in zip(
            t.ORDER, (t.LOAD, *(t.tap(k) for k in t.ORDER[:-1])), strict=True
        ):
            self.assertEqual(t.recorder().marker(t.CONTROL, a), t.tap(a))
            self.assertIn(
                prev, next(j for j in jobs if j.marker == t.marker(a, t.TOOLS)).requires
            )
