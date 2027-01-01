"""Isolate stopping changes, request validity and exact rollback."""

from itertools import pairwise
from unittest import TestCase
from unittest.mock import patch

import dense_three_finish_tools as tools
import dense_three_finish_tools_report as report

f = tools.f


class ToolChecks(TestCase):
    def test_earlier_stop_requires_an_exact_prefix(self):
        base = [([9, 8, 2], "facts")] * 6
        variants = [
            ([9, 8, 2], "facts"),
            ([9, 2], "invalid"),
            ([9, 7, 2], "invalid"),
            ([9, 7], "cutoff"),
            ([2], "invalid"),
            ([9, 8, 7, 2], "answer"),
        ]
        self.assertEqual(report.opening_comparison(base, variants), (5, 1, 2, 4, 0, 1))
        self.assertEqual(report.opening_comparison(variants, base), (5, 1, 1, 0, 4, 0))
        self.assertRaises(ValueError, report.opening_comparison, variants, base[:-1])

    def test_depth_uses_its_own_data_and_resets_to_zero(self):
        from dense_three_depth_tools import stage

        jobs = list(tools.jobs())
        self.assertEqual(len({task.marker for task in jobs}), 8)
        for i, key in enumerate(f.CUTS):
            s = tools.stage(key)
            self.assertEqual((s.b.PAD, s.b.RESET), (f.ZERO, f.RESET))
            self.assertNotEqual(s.ROOT, stage().ROOT)
            self.assertIs(s.Engine.generate.__globals__["stage"](), s)
            group = jobs[i * 4 : i * 4 + 4]
            self.assertEqual(
                [task.marker for task in group], [s.marker(arm) for arm in tools.ORDER]
            )
            for first, second in pairwise(group):
                self.assertIn(first.marker, second.requires)
            with (
                patch.object(f, "deployment", side_effect=lambda k, a: (k, a)),
                patch.object(tools, "config", side_effect=lambda k, a: (k, a)),
            ):
                use = s.Engine.generate.__globals__["trial"].deployment
                self.assertEqual(use(f.RESET), (key, f.ZERO))
                self.assertEqual(use(f.TWICE), (key, f.TWICE))
                self.assertEqual(s.config(f.RESET), (key, f.RESET))
                self.assertRaises(ValueError, use, f.MINUS)
        self.assertRaises(ValueError, tools.stage, "wrong")
