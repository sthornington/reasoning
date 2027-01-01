import unittest
from itertools import product

import numpy as np

import dense_three_twin_report as report

t = report.trial
f = report.fit
m = f.factors


class TestCounterfactualTransfer(unittest.TestCase):
    def setUp(self):
        self.keys = list(
            product(
                ["demo"], range(4), *(range(2) for _ in range(4)), ("ab", "ba", "word")
            )
        )
        self.n = len(self.keys)
        self.who, self.sign, self.other, self.alt = m.layout(self.keys)
        self.v = np.array([2 * k[2 + k[4]] - 1 for k in self.keys])
        self.rng = np.random.default_rng(117)
        self.initial = self.rng.normal(size=(self.n, 8))
        self.estimates = [self.v, self.v * 0.5, self.v * -0.7]

    def test_grouping(self):
        np.testing.assert_array_equal(self.v[self.alt], -self.v[self.other])
        np.testing.assert_array_equal(self.other[self.other], np.arange(self.n))
        answers = [a * (2 * k[5] - 1) for a, k in zip(self.v, self.keys, strict=True)]
        np.testing.assert_array_equal(m.average(self.keys, answers), self.v)
        with self.assertRaises(ValueError):
            m.average(self.keys, answers[:-1])
        with self.assertRaises(ValueError):
            m.average(self.keys[:-1], answers[:-1])
        with self.assertRaises(ValueError):
            m.layout(self.keys + [self.keys[0]])

    def test_exact_selectivity(self):
        goals = m.targets(self.keys, self.estimates, self.initial)
        y = self.sign * self.v
        h, swap = m.interrogate(self.keys, goals[m.PAIRED])
        np.testing.assert_array_equal(np.sign(h), y)
        np.testing.assert_allclose(swap, h[self.other], atol=1.0e-12)
        self.assertAlmostEqual(
            np.linalg.norm(goals[m.PAIRED]), np.linalg.norm(goals[m.OTHER])
        )
        for name in (m.SINGLE, m.OTHER):
            a, b = m.interrogate(self.keys, goals[name])
            np.testing.assert_allclose(h, a, atol=1.0e-12)
            np.testing.assert_allclose(
                b, h if name == m.SINGLE else -swap, atol=1.0e-12
            )

    def test_no_held_teacher_leakage(self):
        w = self.rng.normal(size=(13, 8)).astype("<f4")
        x = self.rng.normal(size=(self.n, len(w)))
        guard = self.rng.normal(size=(3, len(w)))
        guard[1] = guard[0]
        held, weights = m.study(x, guard, self.initial, w, self.keys, self.estimates)
        test = np.array([k[1] == 2 for k in self.keys])
        changed = [np.where(test, -a, a) for a in self.estimates]
        second, other = m.study(x, guard, self.initial, w, self.keys, changed)
        self.assertEqual(set(held), set(m.ORDER[:-1]))
        for a in m.EDITS:
            np.testing.assert_array_equal(held[a][test], second[a][test])
            self.assertFalse(np.array_equal(weights[a], other[a]))
            self.assertLess(np.abs(guard @ (weights[a] - w)).max(), 1e-4)
            self.assertEqual(weights[a].dtype, np.dtype("<f4"))

    def test_staging(self):
        self.assertEqual(len(list(t.calibration())), 5)
        self.assertIn("rows==1600", f.cap.program())
        self.assertEqual(f.cap.N, 1536)
        for p in t.PANELS:
            jobs = list(t.jobs(p))
            arms = f.ORDER if p in t.WORDS else t.ORDER
            self.assertEqual(len(jobs), len(arms) * len(f.CUTS))
            for c in f.CUTS:
                paths = [t.marker(p, c, a) for a in arms]
                self.assertEqual(len(paths), len(set(paths)))
                self.assertEqual(f.head(c, f.BASE), f.head(c, f.RESET))
                self.assertEqual(f.head(c, f.BASE), t.prior.head(c, f.START))
                self.assertEqual(t.engine(c).fit.head(t.RESET), t.prior.head(c, t.BASE))
                if p in t.WORDS:
                    z = t.stage(p, c)
                    self.assertEqual(z.gain.adapter(f.BASE), f.BASE)
                    self.assertEqual(z.gain.RESET, f.RESET)
                    self.assertEqual(z.gain.BASE, f.BASE)
                    self.assertEqual(z.gain.head(m.PAIRED), f.head(c, m.PAIRED))

    def test_columns(self):
        target = {"answer", "flip", "stable", "both", "all"}
        fake = {u: {1, 2} for u in target}
        rows = report.compare(
            "replica", {a: fake for a in f.ORDER[:-1]}, {"direct": {"replica": fake}}
        )
        self.assertIn(
            "| direct | flip | paired | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 |", rows
        )


if __name__ == "__main__":
    unittest.main()
