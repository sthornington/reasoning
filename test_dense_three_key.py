import unittest
from itertools import pairwise

import numpy as np

import dense_three_identifier_wind as wind
import dense_three_key_report as r

trial, fit = r.trial, r.fit


class KeyTransfer(unittest.TestCase):
    def test_dynamic_roster(self):
        seq = [wind.probe.DIGIT + int(c) if c != " " else 1 for c in "237 465 216 343"]
        self.assertEqual(wind.locations(seq, "343"), (12, 0))
        self.assertEqual(wind.locations(seq, "465"), (4, 8))
        self.assertRaises(ValueError, wind.locations, seq, "462")
        self.assertRaises(ValueError, wind.locations, [*seq[:12], *seq[:3]], "237")
        ordinary = seq[:11]
        self.assertEqual(
            wind.locations(ordinary, "237"), wind.probe.locations(ordinary, "237")
        )
        self.assertRaises(ValueError, wind.probe.locations, seq, "343")
        self.assertIsNot(wind.stage(), wind.probe)
        self.assertIn("dense_three_identifier_wind.py", list(wind.jobs())[-1].command)

    def test_center_by_request(self):
        rng = np.random.default_rng(655)
        x = rng.normal(size=(12, 3, 4))
        record_bias = rng.normal(size=(4, 1, 3, 4))
        delta = fit.center(x)
        np.testing.assert_allclose(delta.mean(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(
            fit.center((x.reshape(4, 3, 3, 4) + record_bias).reshape(x.shape)), delta
        )
        self.assertRaises(ValueError, fit.center, x[:-1])

    def test_contrast_transfer(self):
        rng = np.random.default_rng(85)
        x = rng.normal(size=(80, 10))
        target = rng.normal(size=80)
        positions = np.arange(18).reshape(6, 3)
        key = rng.normal(size=10)
        estimates = fit.learn(x, target, key, positions)
        ordinary, paired, rotated = (estimates[a] for a in fit.EDITS)

        def error(w):
            return np.linalg.norm(fit.center((x @ w - target)[positions]))

        self.assertLess(error(paired), error(ordinary))
        self.assertLess(error(paired), error(rotated))
        self.assertLess(
            np.linalg.norm(x @ ordinary - target), np.linalg.norm(x @ paired - target)
        )
        positive = fit.learn(x, x @ key, key, positions)
        for arm in [fit.PLAIN, fit.PAIR]:
            np.testing.assert_allclose(positive[arm], key, atol=1e-6)
        self.assertRaises(ValueError, fit.learn, x, target, key, positions * 0)

    def test_trial_conditions(self):
        self.assertEqual(trial.sessions().ORDER, trial.EXEC)
        self.assertEqual(trial.sessions().b.PAD, fit.BASE)
        self.assertIsNot(trial.sessions().s, trial.older.stage().s)
        self.assertEqual(fit.trace.stage().LAYERS, (12,))
        self.assertEqual(fit.trace.source.stage().LAYERS, (0, 12))
        self.assertIn("bridge.depth==1", fit.trace.stage().program())
        self.assertEqual(fit.path(fit.RESET), fit.path(fit.BASE))
        for panel in (trial.DIRECT, trial.TOOLS):
            jobs = list(trial.jobs(panel))
            self.assertEqual(len(jobs), 5)
            self.assertIn(fit.READY, jobs[0].requires)
            for a, b in pairwise(jobs):
                self.assertIn(a.marker, b.requires)
