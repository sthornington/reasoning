import unittest
from itertools import product

import numpy as np

import dense_three_tangent_report as r

t = r.trial
f = r.fit
m = r.f
study = r.study


class SharedChanges(unittest.TestCase):
    def setUp(self):
        self.keys = list(
            product(
                ["a"], range(4), *(range(2) for _ in range(4)), ("word", "ab", "ba")
            )
        )
        n = len(self.keys)
        rng = np.random.default_rng(10001)
        self.x = rng.normal(size=(n, 18))
        self.guard = rng.normal(size=(4, 18))
        self.start = rng.normal(size=(n, 8))
        self.votes = [rng.uniform(-1, 1, size=n) for _ in range(3)]

    def test_restrictions(self):
        j = m.solver.signal_and_jacobian(self.start)[1]
        for mode in m.MODES:
            p = m.restrict(j, mode)
            np.testing.assert_allclose(m.restrict(p, mode), p, atol=1e-10)
            self.assertAlmostEqual(np.sum(p * (j - p)), 0)
        with self.assertRaises(ValueError):
            m.restrict(j, "unregistered")

    def test_fit_and_polarity(self):
        d = m.deltas(self.x, self.guard, self.start, self.keys, self.votes)
        step = d[m.COMMON]
        self.assertEqual(np.linalg.matrix_rank(step), 1)
        np.testing.assert_array_equal(step[:, :4], 0)
        np.testing.assert_array_equal(step, -d[m.REVERSE])
        for arm in m.EDITS:
            np.testing.assert_allclose(self.guard @ d[arm], 0, atol=1e-8)
        self.assertEqual(m.parent.solver.RIDGE, 0.01)
        self.assertEqual(m.solver.RIDGE, 0.0001)
        key = next(k for k in self.keys if k[6] == "ba")
        i = self.keys.index(key)
        votes = [np.ones(len(self.keys))] * 3
        _, rhs = m.problem(self.keys, votes, self.start)
        y = m.solver.signal_and_jacobian(self.start)[0]
        self.assertAlmostEqual(
            rhs[i, 0] + y[i], (1 - 2 * key[5]) * np.sqrt(np.mean(y * y))
        )

    def test_independent_solver(self):
        analytical = m.sweep(self.x, self.guard, self.start, self.keys, self.votes)
        self.assertEqual(len(analytical), 72)
        held, _ = m.study(
            self.x, self.guard, self.start, np.zeros((18, 8)), self.keys, self.votes
        )
        for a in m.MODES:
            np.testing.assert_allclose(
                analytical[a, 0.0001, "long", 0.5], held[a], atol=2.0e-5
            )
        with self.assertRaises(ValueError):
            m.solve(np.array([[1, 2], [0, 4]]), np.ones((2, 1)), 1e-3)
        with self.assertRaises(ValueError):
            m.solve(np.zeros((2, 2)), np.ones((2, 1)), 1e-3)

    def test_pipeline(self):
        stages = [
            *r.tests.calibration(),
            *(j for p in t.PANELS for j in r.tests.jobs(p)),
        ]
        self.assertEqual(len(stages), 78)
        self.assertEqual(len({j.marker for j in stages}), len(stages))
        for j in stages:
            self.assertTrue(j.key.startswith("tangent-"))
        for c in f.CUTS:
            self.assertEqual(f.head(c, f.BASE), study.source.head(c, f.BASE))
            self.assertEqual(t.engine(c).fit.head(m.BRIEF), f.head(c, m.BRIEF))
            self.assertNotEqual(t.ROOT, r.paired.trial.ROOT)
            for p in t.WORDS:
                self.assertEqual(t.stage(p, c).gain.head(m.COMMON), f.head(c, m.COMMON))
                self.assertNotEqual(
                    t.marker(p, c, f.BASE), r.paired.trial.marker(p, c, f.BASE)
                )

    def test_tables(self):
        result = {u: {("route", 3)} for u in f.UNITS}
        models = {a: result for a in f.ORDER[:-1]}
        refs = {"direct": {r.paired.prior.JOINT: result}}
        self.assertTrue(r.families(models, refs))
        self.assertTrue(r.compare(r.paired.prior.JOINT, models, refs))


if __name__ == "__main__":
    unittest.main()
