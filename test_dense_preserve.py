"""Check nested projection, matched retention and the deployment controls."""

import unittest

import dense_preserve_report as r


class Preserve(unittest.TestCase):
    def test_reflection_preserves_gram_but_not_protection(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Run numerical tests in the offline study image")
        rng = np.random.default_rng(19)
        x, guard, old = (rng.normal(size=(n, 90)) for n in (40, 10, 15))
        y = rng.normal(size=(40, 2))
        signs = r.fit.reflected(old)
        np.testing.assert_allclose(old @ old.T, signs @ signs.T)
        np.testing.assert_allclose(old**2, signs**2)
        pair = np.tile(y, (1, 2))
        w = r.fit.protect(x, guard, pair, old)
        self.assertLess(np.abs(guard @ w).max(), 1e-5)
        self.assertLess(np.abs(old @ w[:, :2]).max(), 1e-5)
        self.assertLess(np.abs(signs @ w[:, 2:]).max(), 1e-5)
        self.assertGreater(np.abs(old @ w[:, 2:]).max(), 0.1)
        self.assertLess(np.mean((x @ w - pair) ** 2), 0.04)
        pair[1, 2] += 1
        with self.assertRaises(ValueError):
            r.fit.protect(x, guard, pair, old)

    def test_exact_retention(self):
        a = ({1, 2, 3}, set(range(5)))
        b = ({1, 2, 8}, set(range(9)))
        c = ({1, 2, 3}, set(range(8)))
        d = ({1, 3, 7}, set(range(10)))
        self.assertEqual(r.joint_check(a, b, c, d), [3, 1, 0, 1, 5, 4, 3, 5, "yes"])
        self.assertEqual(r.joint_check(a, b, c, c)[-1], "no")
        self.assertEqual(r.joint_check(a, b, (c[0], set(range(7))), d)[-1], "no")

    def test_same_search_histories(self):
        old = ({1, 2, 3, 4, 5}, {1, 2, 4})
        now = ({1, 2, 3, 6}, {1, 3, 6})
        self.assertEqual(r.endpoints(old, now), [3, 1, 2, 1, 1, 1, 1])
        with self.assertRaises(ValueError):
            r.endpoints(old, ({1}, {2}))

    def test_isolated_trials(self):
        before = list(r.trial.original.sequence())
        new = list(r.trial.sequence())
        self.assertEqual(before, list(r.trial.original.sequence()))
        self.assertEqual(len(new), 54)
        self.assertEqual(len({w.marker for w in before + new}), 106)
        self.assertEqual(len({w.key for w in before + new}), 106)
        for w in new[4:]:
            self.assertIn("dense_preserve_trial.py", w.command)
        for key in r.fit.FILES:
            for depth in (True, False):
                base = r.trial.original.paired(depth)
                test = r.trial.driver().paired(depth)
                name = key + "-" + r.trial.check.JOINT
                self.assertEqual(base.marker(name), test.marker(name))
                self.assertEqual(
                    base.marker(r.trial.check.TEACHER),
                    test.marker(r.trial.check.TEACHER),
                )
