import itertools
import unittest

import dense_additive_report as r
import dense_family_report as f

a = r.a


class SubtractPreference(unittest.TestCase):
    def test_rows(self):
        import numpy as np

        x = np.array([6.0, 2.0])
        z = np.array([2.0, -2.0])
        y = np.array([-1.0, -2.0])
        rows = a.combine({a.r.EFFECT: x, a.r.ZERO: z, a.r.ANSWER: y})
        for k, w in (
            (a.EFFECT, x - z),
            (a.ANSWER, y - z),
            (a.REVERSE, z - x),
            (a.HALF, x - 0.5 * z),
        ):
            self.assertEqual(rows[k][1], 0.0)
            np.testing.assert_array_equal(rows[k][0], w)

    def test_distinct_required_wins(self):
        panels = {
            k: [{0} for j in range(4)]
            for k in (r.r.PAD, r.r.EFFECT, a.ANSWER, a.REVERSE)
        }
        panels[a.EFFECT] = [{0, 1} for j in range(4)]
        actions = {k: {"search": {0}, "reading": {1}} for k in (r.r.PAD, a.EFFECT)}
        self.assertTrue(r.passes(panels, actions))
        panels[a.EFFECT][2] = {1, 2}
        self.assertFalse(r.passes(panels, actions))

    def test_pair_totals(self):
        self.assertEqual(f.by_pair({0, 1, 51}, {4, 8, 9, 125}), (4, 3, 2, 5, 1, -1, 1))
        with self.assertRaises(ValueError):
            f.by_pair({0, 1}, {256})

    def test_all_trials_share_files(self):
        jobs = list(a.jobs())
        self.assertEqual(len(jobs), 11)
        self.assertEqual(jobs[-1].marker, a.marker(r.r.RESET, True))
        for before, after in itertools.pairwise(jobs):
            self.assertIn(before.marker, after.requires)
