import unittest
from itertools import pairwise

import numpy as np

import dense_three_axis_report as r

fit, trials = r.fit, r.trial


class AxisChecks(unittest.TestCase):
    def test_constrained_solution(self):
        rng = np.random.default_rng(793)
        x = rng.normal(size=(50, 9))
        protected = np.eye(9)[:3]
        suffix = np.tile(np.arange(9, dtype=float), (8, 1)) + rng.normal(
            scale=0.001, size=(8, 9)
        )
        v = fit.direction(x, protected, suffix)
        np.testing.assert_allclose(protected @ v, 0, atol=1e-11)
        gram = x.T @ x + fit.key.RIDGE * np.eye(9)
        np.testing.assert_allclose((gram @ v)[3:], suffix.mean(axis=0)[3:], atol=1e-11)
        w = np.ones(9)
        peaks = np.array([1.5, 2.5])
        step = fit.scale(v, w, suffix, peaks)
        self.assertAlmostEqual(
            np.min(peaks - (suffix @ (w - step * v)).reshape(-1, 4).max(axis=1)), 1
        )
        self.assertRaises(ValueError, fit.scale, -v, w, suffix, peaks)
        self.assertRaises(ValueError, fit.scale, v, w, suffix, peaks[:1])
        self.assertRaises(
            ValueError, fit.direction, x, protected, np.r_[suffix, -suffix]
        )
        self.assertRaises(ValueError, fit.direction, x, np.eye(9), suffix)

    def test_instrument_and_direct_trials(self):
        z = r.study()
        self.assertEqual(z.trial.stage().sessions().ORDER, fit.ORDER)
        self.assertIs(z.replay.study().key, z.trial.stage())
        self.assertIsNot(z.trial.stage(), r.prior.trial.stage())
        self.assertEqual(fit.path(fit.BASE), fit.path(fit.RESET))
        self.assertEqual(z.replay.study().ROOT, fit.ROOT / "locked")
        cases = list(trials.jobs(trials.TOOLS))
        direct = list(trials.jobs(trials.DIRECT))
        probes = list(trials.jobs(trials.LOCK))
        self.assertEqual([len(x) for x in [cases, direct, probes]], [5, 5, 3])
        self.assertEqual(len({j.marker for j in cases + direct + probes}), 13)
        for tasks in (cases, direct):
            self.assertIn(fit.READY, tasks[0].requires)
            for a, b in pairwise(tasks):
                self.assertIn(a.marker, b.requires)
        for j in probes:
            self.assertIn(cases[-1].marker, j.requires)
            self.assertIn(j.marker, r.milestones())
        for j in cases + direct + probes:
            self.assertIn(trials.SCRIPT.name, j.command)
