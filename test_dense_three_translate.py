import unittest
from itertools import pairwise

import numpy as np

import dense_three_translate_report as r

trial, fit = r.trial, r.fit


class ReadoutTest(unittest.TestCase):
    def test_pair_controls(self):
        idx = fit.wrong_indices()
        start = 0
        for count in fit.SECTIONS:
            end = start + count
            self.assertEqual(sorted(idx[start:end]), list(range(start, end)))
            self.assertTrue((idx[start:end] != np.arange(start, end)).all())
            start = end
        self.assertEqual(start, fit.trace.N)

    def test_match_is_change_from_prior(self):
        data = np.eye(5)
        teacher = np.roll(data, 1, axis=1)
        old = np.arange(20).reshape(4, 5)
        wrong = np.roll(np.arange(5), 1)
        match, shift = fit.learn(data, teacher, old, wrong, 1.0)
        target = teacher @ old.T
        np.testing.assert_allclose(match.T, (old.T + target) / 2)
        np.testing.assert_allclose(shift.T, (old.T + target[wrong]) / 2)
        self.assertRaises(ValueError, fit.learn, data, teacher, old, np.arange(5))

    def test_edit_exactly_specified_rows(self):
        size = fit.e.e.BYTES + 11280
        stride = fit.trace.D * 4
        head = b"0" * size
        a, b = (x * (fit.ROWS * stride) for x in (b"A", b"B"))
        start = size - len(a)
        for arm, expected in [
            (fit.GATE, head[:-stride] + a[-stride:]),
            (fit.CHOICE, head[:start] + a[:-stride] + head[-stride:]),
            (fit.BOTH, head[:start] + a),
            (fit.WRONG, head[:start] + b),
        ]:
            result = fit.splice(head, arm, a, b)
            self.assertEqual(result, expected)
        self.assertRaises(ValueError, fit.splice, head, fit.GATE, a[1:], b)
        self.assertRaises(ValueError, fit.splice, head, fit.RESET, a, b)
        self.assertEqual(fit.path(fit.RESET), fit.path(fit.BASE))

    def test_queue_preserves_controls(self):
        direct = list(trial.jobs(trial.DIRECT))
        self.assertEqual(direct[0].marker, trial.marker(fit.BOTH))
        self.assertEqual(trial.marker(fit.BASE), trial.previous.marker(fit.BASE))
        self.assertEqual(direct[-1].marker, trial.marker(fit.RESET))
        for jobs in (direct, list(trial.jobs(trial.TRANSFER)), list(r.tools.jobs())):
            for a, b in pairwise(jobs):
                self.assertIn(a.marker, b.requires)
        paths = list(r.milestones())
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(r.tools.stage().b.PAD, fit.BASE)
        self.assertEqual(r.tools.stage().b.RESET, fit.RESET)
        self.assertNotEqual(r.tools.stage().ROOT, r.tools.x.d.tools.stage().ROOT)
        self.assertIsNot(r.tools.stage().s, r.tools.x.d.tools.stage().s)
        self.assertRaises(ValueError, trial.marker, fit.CHOICE, trial.TRANSFER)
        self.assertRaises(ValueError, r.tools.deployment, fit.WRONG)
