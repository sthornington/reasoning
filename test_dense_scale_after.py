"""Checks for post-answer controls and symmetry measurements."""

from pathlib import Path
from unittest import TestCase

import numpy as np

import dense_scale_after_impact as g
import dense_scale_replay_panel as replay

a, z = g.a, g.z
t = z.t


class After(TestCase):
    def test_controls(self):
        qs = t.generate(29)[a.s.TEST]
        ids = [[5110, i] for i in range(len(qs))]
        out = a.expand(qs, ids)
        n = len(qs)
        self.assertEqual(len(out), 5 * n)
        for i, q in enumerate(qs):
            options = [out[i + n * j][-1] for j in range(1, 5)]
            self.assertEqual(tuple(options[:2]), z.options(q))
            self.assertEqual(set(options), set(z.TOKENS.values()))
            for j in range(1, 5):
                self.assertEqual(out[i + n * j][:-1], ids[i])
        self.assertRaises(ValueError, a.expand, qs, ids[:-1])
        self.assertRaises(ValueError, a.expand, qs, ids[:1] * n)

    def test_symmetry(self):
        x = np.arange(48, dtype=float).reshape(12, 4)
        self.assertEqual(g.opposition(x, -x), 0)
        self.assertAlmostEqual(g.opposition(x, -2 * x), 1 / 3)
        self.assertEqual(g.opposition(x, 0 * x), 1)
        self.assertRaises(ValueError, g.opposition, x, x)

    def test_norm_and_retention(self):
        f = np.array([[0.2, -0.5], [0.25, 0.4], [-0.4, 0.75], [1, 0.3]])
        before = np.array([True, True, False, True])
        after = np.array([True, False, True, True])
        n, u, v, med, high, *counts = g.summary(f, before, after, 0.2)
        self.assertEqual(n, 4)
        self.assertAlmostEqual(med, 1.0)
        self.assertAlmostEqual(high, 1.5)
        self.assertAlmostEqual(u, 0.325)
        self.assertAlmostEqual(v, 0.45)
        self.assertEqual(counts, [3, 3, 2])

    def test_dependencies(self):
        jobs = list(a.jobs())
        self.assertLess(a.stage().TOTAL + len(a.stage().REPEATS), 1537)
        for x in jobs:
            self.assertIn(x.marker, g.job().requires)
            self.assertIn(z.stage().marker(a.c.RESET), x.requires)
        stage = replay.build(a.d, Path(__file__))
        items = list(replay.jobs(a.d, Path(__file__), stage, "check"))
        self.assertEqual(len(items), 6)
        self.assertTrue(all(i.marker in items[-1].requires for i in items[:-1]))
        self.assertEqual(stage.marker(a.c.BASE), t.student().marker(a.c.BASE))
        self.assertNotEqual(stage.marker(a.c.RESET), t.student().marker(a.c.RESET))
        self.assertRaises(ValueError, stage.marker, "own", t.LONG)

    def test_after_fit(self):
        import dense_scale_after_fit as fit

        rng = np.random.default_rng(5544)
        train, guard, weights = (rng.normal(size=(n, 36)) for n in (4, 5, 2))
        raw = np.vstack([train, rng.normal(size=(16, 36))])
        leg, oth = fit.positions(raw, train)
        self.assertRaises(ValueError, fit.positions, raw[::-1], train)
        self.assertRaises(ValueError, fit.positions, raw[:-1], train)
        got = fit.fit(train, guard, weights.T, leg, oth)
        self.assertEqual(set(got), {fit.REBUILD, *fit.ARMS})
        for name, (reader, factor) in got.items():
            np.testing.assert_allclose(train @ reader, train @ weights.T, atol=1e-8)
            np.testing.assert_allclose(guard @ reader, 0, atol=1e-8)
            self.assertEqual(factor, 0.5 if name == "half" else 1)
        np.testing.assert_array_equal(got["half"][0], got[fit.REBUILD][0])
        for treatment, zero, unseen in (("finish", leg, oth), ("other", oth, leg)):
            np.testing.assert_allclose(zero @ got[treatment][0], 0, atol=1e-8)
            self.assertGreater(np.linalg.norm(unseen @ got[treatment][0]), 1)

    def test_after_panels(self):
        import dense_scale_after_trial as trial

        self.assertIn(g.READY, trial.d.job().requires)
        self.assertEqual(len(trial.MODES), 4)
        jobs = [item for m in trial.MODES for item in trial.jobs(m)]
        self.assertEqual(len(jobs), 16)
        self.assertTrue(all(trial.d.READY in j.requires for j in jobs))
        self.assertEqual(len({j.marker for j in jobs}), 16)
        self.assertEqual(len({j.key for j in jobs}), 16)
        for n in range(0, 16, 4):
            self.assertTrue(
                all(j.marker in jobs[n + 3].requires for j in jobs[n : n + 3])
            )

    def test_recovered(self):
        import dense_scale_after_report as report

        qs = t.generate(923)[a.s.TEST][:4]
        kinds = {q.kind for q in qs}
        before = [[q.uid, "", 24, False, None] for q in qs]
        after = [row.copy() for row in before]
        for i in (0, 1, 2):
            after[i][2:4] = [1, True]
        after[0][1] = qs[0].answer
        after[1][1] = next(k for k in a.s.CODES[qs[1].code] if k != qs[1].answer)
        after[2][1] = "unknown"
        self.assertEqual(report.outcomes(qs, before, after, kinds), [1, 1, 4, 3, 1])
        self.assertRaises(ValueError, report.outcomes, qs, before, after[::-1], kinds)
        after[3][2] = 23
        self.assertRaises(ValueError, report.outcomes, qs, before, after, kinds)
