"""Intervention tests for repeated generated actions."""

from itertools import pairwise
from unittest import TestCase

import dense_three_repetition_report as r

x = r.x


class RepeatedVerdict(TestCase):
    def test_mask_only_requested_columns(self):
        import numpy as np

        name = "blk.18.ffn_down.weight" + x.e.w.B
        weight = np.ones((7, 16), dtype="<f2")
        data = {name: weight}
        for arm, slots in x.DROP.items():
            other = x.masked(data, arm)
            self.assertEqual(tuple(np.flatnonzero(~other[name].any(axis=0))), slots)
            self.assertTrue(weight.all())
        weight[:, 13] = 0
        self.assertRaises(ValueError, x.masked, data, "noVerdict")

    def test_must_complete_suffix(self):
        items = [((1, 2, 3, 5), ""), ((4, 5, 6, 2), "")]
        target = [[1, 2, 3, 9], [4, 5, 6, 2]]
        self.assertEqual(r.rate(items, target), 1)
        self.assertEqual(r.copied(items, target), {0, 1})
        self.assertRaises(ValueError, r.copied, items, target[:1])

    def test_fixed_reference_and_rollback(self):
        jobs = list(x.jobs())
        for a, b in pairwise(jobs):
            self.assertIn(a.marker, b.requires)
        self.assertIn(x.card.marker(x.e.STACK), jobs[1].requires)
        self.assertEqual(jobs[-1].marker, x.marker(x.RESET))
        self.assertEqual(len(set(x.earlier())), 144)
