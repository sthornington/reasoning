"""Audit the partition and distinguish shared failures from individual misses."""

from unittest import TestCase

import rule_teacher_gaps as g


class TeacherGaps(TestCase):
    def test_recovery_tracks_gains_losses_and_shared_timeouts_separately(self):
        traces = {i: ("missing", i == 1, i == 1, False) for i in range(7)}
        args = ({0, 1, 2, 3, 4}, {0, 4}, {1, 2, 4, 5}, {1, 2, 3}, traces, [{1}, {3}])
        self.assertEqual(g.recovered(*args), [2, 3, 2, 1, 1, 1, 2, 1, 1, 1])
        self.assertRaises(ValueError, g.recovered, *args[:3], {0}, *args[4:])
        self.assertRaises(ValueError, g.recovered, *args[:4], {}, args[5])

    def test_shorter_conditions_ignore_cases_outside_shared_misses(self):
        self.assertEqual(g.shorter({1, 2, 3, 4}, {1, 3, 5}, {2, 3, 5}), [4, 1, 1, 1, 1])

    def test_patterns_keep_case_identity(self):
        goal = set(range(8))
        wide = {4, 5, 6, 7, 9}
        cut = {2, 3, 6, 7, 9}
        edit = {1, 3, 5, 7, 9}
        self.assertEqual(g.partition(goal, wide, cut, edit), [8] + [1] * 8)
        self.assertEqual(
            g.partition({0, 1, 3, 4}, wide, cut, edit), [4, 0, 0, 0, 1, 1, 0, 1, 1]
        )
        self.assertEqual(g.common_misses(goal, [wide, cut, edit]), {0})
        self.assertEqual(g.common_misses(goal, [wide, cut, edit, {0}]), set())
        self.assertRaises(ValueError, g.common_misses, goal, [])

    def test_no_credit_for_an_indirect_route(self):
        outcomes = {
            1: ("detour", False, False, False),
            2: ("missing", True, True, False),
            3: ("minimal", False, False, False),
        }
        self.assertEqual(g.attribution({1, 2}, outcomes), [2, 1, 1, 0, 0, 0, 1, 1, 0])
        self.assertRaises(ValueError, g.attribution, {3}, outcomes)
        self.assertRaises(KeyError, g.attribution, {4}, outcomes)

    def test_require_matching_exports(self):
        cfg = {"model": "x", "adapter": "y", "budget": 768}
        g.same_export(cfg, dict(cfg))
        for field in cfg:
            self.assertRaises(ValueError, g.same_export, cfg, {**cfg, field: 1})
        self.assertRaises(
            ValueError, g.same_export, {**cfg, "budget": 24}, {**cfg, "budget": 24}
        )
