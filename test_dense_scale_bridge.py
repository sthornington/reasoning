"""Reference equations and physical controls for the last-position predictor."""

from unittest import TestCase

import numpy as np

import dense_scale_bridge_trial as trial

b = trial.d
x = b.x


class Bridge(TestCase):
    def test_probe(self):
        self.assertIn("ffn_swiglu-22", x.code(x.FIT))
        self.assertIn("hidden = 4864", x.code(x.FIT))
        self.assertIn("hidden = 8448", x.code(x.PARENT))
        self.assertIn("state.last[45]", x.code(x.FIT))
        self.assertEqual(x.code(x.FIT), x.code(x.BACK))
        self.assertEqual(len(x.HISTORY), 192)
        self.assertTrue(
            all(i < 384 and i % 8 < 4 and (i ^ 2) in x.HISTORY for i in x.HISTORY)
        )

    def test_ridge(self):
        rng = np.random.default_rng(5)
        rows = rng.normal(size=(42, 17))
        y = rng.normal(size=(11, 4))
        expected = np.linalg.solve(
            rows.T @ rows + b.RIDGE * np.eye(17), rows[:11].T @ y
        )
        np.testing.assert_allclose(
            b.learn(rows[:11], rows[11:], y), expected, atol=1e-9
        )

    def test_factors(self):
        rng = np.random.default_rng(49)
        hidden = rng.normal(size=(40, 4, 72))
        start = rng.normal(size=(40, 32))
        target = start + rng.normal(size=start.shape)
        basis, updates = b.predict(hidden, start, target, [i ^ 1 for i in range(40)])
        old = {
            b.A: rng.normal(size=(4, 72)).astype("<f2"),
            b.B: rng.normal(size=(32, 4)).astype("<f2"),
        }
        stats = {}
        for m in b.ARMS:
            changed = b.expand(old, updates[m], basis)
            self.assertEqual(changed[b.A].shape, (32, 72))
            self.assertEqual(changed[b.B].shape, (32, 32))
            orig = old[b.A].astype(float).T @ old[b.B].astype(float).T * 0.5
            after = changed[b.A].astype(float).T @ changed[b.B].astype(float).T / 16
            np.testing.assert_allclose(after - orig, updates[m] @ basis, atol=4e-4)
            stats[m] = b.diagnostic(changed, hidden, start, target)
        self.assertEqual(stats[b.NULL], [1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertLess(stats[b.PLAIN][0], stats[b.PROTECT][0])
        self.assertLess(sum(stats[b.PROTECT][1:4]), sum(stats[b.PLAIN][1:4]))
        self.assertLess(stats[b.PROTECT][0], stats[b.WRONG][0])
        self.assertRaises(ValueError, b.predict, hidden, start, target, list(range(40)))
        self.assertEqual(b.EXTRA, 215040)

    def test_schedule(self):
        capture = list(x.jobs())
        self.assertEqual(len(capture), 4)
        self.assertEqual(set(trial.job().requires), {v.marker for v in capture[1:]})
        for mode in trial.MODES:
            checks = list(trial.jobs(mode))
            self.assertEqual(len(checks), 5)
            for k in checks:
                self.assertIn(b.READY, k.requires)
                self.assertIn(x.marker(x.BACK), k.requires)
            self.assertTrue(all(v.marker in checks[-1].requires for v in checks[:-1]))
