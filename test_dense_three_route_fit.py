"""Verify that the command and source edits address disjoint positions."""

from itertools import pairwise
from unittest import TestCase

import dense_three_route_fit_report as report

edit, trial, tools = report.edit, report.trial, report.tools


class ToolEdit(TestCase):
    def test_first_error_counts_the_missing_field_once(self):
        for kind, n, pos, expected in (
            ("FACT", 4, 2, "name"),
            ("WEB", 11, 8, "month"),
            ("YES", 10, 3, "card"),
            ("NO", 10, 5, "format"),
        ):
            truth = [5] * (n - 1) + [2]
            self.assertEqual(report.first_error(kind, truth, truth), "exact")
            self.assertEqual(
                report.first_error(kind, truth, truth[:pos] + [2]), expected
            )
            self.assertEqual(report.first_error(kind, truth, truth[:-1]), "end")
            self.assertRaises(ValueError, report.first_error, kind, truth[1:], truth)

    def test_only_suppress_stops_at_interior_positions(self):
        import numpy as np

        info = np.zeros((7, 9))
        info[3:, 1] = [2, 0, -7, 3]
        roles = np.array([[1, 1], [1, -1], [-1, 0]])
        mid = np.array([False] * 3 + [True] * 3 + [False])
        y = edit.targets(info, roles, mid)
        np.testing.assert_array_equal(y[:3, 1:], np.eye(3) * edit.MARGIN)
        np.testing.assert_array_equal(y[3:, 0], [-6, -4, 0, 0])
        self.assertTrue((y[3:, 1:] == 0).all())
        mid[0] = True
        self.assertRaises(ValueError, edit.targets, info, roles, mid)

    def test_protect_other_stage_and_keep_zero_slots(self):
        import numpy as np

        rng = np.random.default_rng(992)
        x = rng.normal(size=(20, 48))
        y = np.zeros((20, 4))
        y[:6, 0] = -2
        y[6:11, 1:] = rng.normal(size=(5, 3))
        masks = np.c_[y[:, 0] != 0, y[:, 1] != 0]
        fit = edit.solve(x, y, masks)
        np.testing.assert_allclose(x[6:] @ fit[:, 0], 0, atol=1e-6)
        np.testing.assert_allclose(x[:6] @ fit[:, 1:], 0, atol=1e-6)
        head = rng.normal(size=(5, 16))
        axis = edit.directions(head)
        a = np.zeros((16, 48), dtype="<f2")
        b = np.zeros((16, 16), dtype="<f2")
        for arm in edit.EDITS:
            u, v = edit.change(a, b, fit, axis, arm)
            target = x @ fit
            if arm == edit.SWAP:
                target = target[:, [0, 2, 1, 3]]
            if arm == edit.CHOOSE:
                target[:, 0] = 0
            if arm == edit.CONTINUE:
                target[:, 1:] = 0
            actual = x @ u.T @ v.T @ head.T / 8
            np.testing.assert_allclose(actual, np.c_[target, target[:, 3]], atol=0.004)
            self.assertFalse(u[13:].any() or v[:, 13:].any())
        a[10, 2] = 1
        self.assertRaises(ValueError, edit.change, a, b, fit, axis, edit.BOTH)

    def test_independent_rollbacks(self):
        self.assertEqual(len(trial.held()), 756)
        self.assertEqual(len(set(trial.held())), 756)
        self.assertTrue(all(i >= 384 for i in trial.held()))
        later = list(tools.jobs())
        self.assertEqual(len({job.marker for job in later}), 12)
        for i, key in enumerate(edit.f.CUTS):
            program = list(trial.jobs(key))
            group = later[i * 6 : i * 6 + 6]
            self.assertEqual(len(program), 8)
            self.assertIn(program[-1].marker, group[0].requires)
            self.assertEqual(tools.stage(key).b.PAD, edit.BASE)
            for jobs in (program, group):
                for a, b in pairwise(jobs):
                    self.assertIn(a.marker, b.requires)
