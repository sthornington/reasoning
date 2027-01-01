"""Keep word preference independent of the answer, and roll back both studies."""

from itertools import pairwise
from unittest import TestCase

import dense_three_format_report as r

edit, trial = r.edit, r.trial


class WordCheck(TestCase):
    def test_axis_has_equal_word_effect(self):
        import numpy as np

        head = np.random.default_rng(707).normal(size=(7, 40))
        np.testing.assert_allclose(
            head @ edit.axis(head), [1, 1, 0, 0, 0, 0, 0], atol=1e-8
        )
        self.assertRaises(ValueError, edit.axis, head * 0)

    def test_matched_comparisons(self):
        early = list(trial.jobs(trial.SHORT))
        later = list(trial.jobs(trial.LONG))
        self.assertEqual(len({z.marker for z in early + later}), 11)
        self.assertIn(early[-1].marker, later[0].requires)
        for jobs in early, later:
            for a, b in pairwise(jobs):
                self.assertIn(a.marker, b.requires)
        self.assertRaises(ValueError, trial.marker, trial.SHORT, "wrong")
        self.assertRaises(ValueError, edit.path, edit.BASE)

    def test_tools_start_and_end_on_the_reference(self):
        jobs = list(r.tools.jobs())
        s = r.tools.stage()
        self.assertEqual(s.b.PAD, edit.BASE)
        self.assertEqual(s.b.RESET, edit.RESET)
        self.assertEqual([j.marker for j in jobs], [s.marker(k) for k in edit.ORDER])
        self.assertIs(
            s.Engine.generate.__globals__["trial"].deployment, edit.deployment
        )
        self.assertIn(trial.marker(trial.SHORT, edit.RESET), jobs[0].requires)
        for a, b in pairwise(jobs):
            self.assertIn(a.marker, b.requires)
