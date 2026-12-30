"""Check the cross-domain guard and scheduling of shared deployments."""

import unittest
from itertools import pairwise
from unittest.mock import patch

import dense_breadth as t
import dense_breadth_report as r


class TestTransfer(unittest.TestCase):
    def test_native_collector_gets_only_plan_and_inputs(self):
        views = {mode: ({"order": mode}, ([], [], {}), [2, 1]) for mode in t.p.ORDERS}
        with patch.object(t.p, "collect", autospec=True, side_effect=[1, 2]) as collect:
            actual = t.collect("proc", {}, views)
        self.assertEqual(list(actual.values()), [1, 2])
        for call, mode in zip(collect.call_args_list, t.p.ORDERS, strict=True):
            self.assertEqual(call.args, ("proc", {}, mode, *views[mode][:2]))
            self.assertEqual(len(views[mode]), 3)

    def test_gains_lost(self):
        base = {0, 1, 5, 6}
        edit = {0, 2, 5}
        self.assertEqual(r.overlap(set(range(4)), base, edit), [3, 4, 2, 2, 1, 1])
        self.assertEqual(r.overlap(set(), base, edit), [3, 0, 0, 0, 0, 0])

    def test_recovery_requires_the_same_success(self):
        self.assertEqual(
            r.rescue({1, 2, 3, 4, 5}, {1, 2, 3}, {1, 4}, {2, 4, 5, 6}),
            [2, 1, 1, 1],
        )

    def test_game_replay(self):
        b = r.broad
        original = {
            k: {"rows": [], "games": [[1]], "calls": [[1, [[2, "closed"]]]]}
            for k in b.p.ORDERS
        }
        revised = {k: {**doc, "games": [[2]]} for k, doc in original.items()}
        with (
            patch.object(b, "read", return_value={"data": original}),
            patch.object(b.p, "checked", return_value=({}, revised)),
            self.assertRaisesRegex(ValueError, "replay failed"),
        ):
            b.compare(b.REPLAY, None, None)
        jobs = list(b.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 4)
        self.assertTrue(all(j.marker in jobs[-1].requires for j in jobs[:-1]))

    def test_jobs(self):
        jobs = list(t.jobs())
        self.assertEqual(len(jobs), 5)
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        for j, k in pairwise(jobs[:3]):
            self.assertIn(j.marker, k.requires)
        for run, trial in zip(jobs[:2], jobs[3:], strict=True):
            self.assertIn(run.marker, trial.requires)
            self.assertIn(jobs[2].marker, trial.requires)
        with self.assertRaises(ValueError):
            t.dest(t.RESET, t.PANEL)

    def test_reset(self):
        stub = {"search": set(), "reading": set()}
        with (
            patch.object(t, "tool_config", return_value={}),
            patch.object(t, "read", return_value={}),
            patch.object(t.v.t, "groups", return_value=stub),
            patch.object(t.BASE, "checked", return_value=stub),
            patch.object(t.v.t, "replay", side_effect=[["a"], ["b"]]),
            self.assertRaisesRegex(ValueError, "reopening"),
        ):
            t.tool_results(t.RESET)

    def test_second_replay(self):
        control = r.c
        jobs = list(control.jobs())
        self.assertIn(t.dest(t.RESET, t.TOOLS), jobs[0].requires)
        self.assertEqual(len(jobs), 3)
        for j, k in pairwise(jobs):
            self.assertIn(j.marker, k.requires)
        with (
            patch.object(control, "config", return_value={}),
            patch.object(control, "read", return_value={}),
            patch.object(t.v.t, "groups", return_value={}),
            patch.object(t, "tool_results", return_value={}),
            patch.object(t.v.t, "replay", side_effect=[["a"], ["b"]]),
            self.assertRaisesRegex(ValueError, "Reopening"),
        ):
            control.checked(control.RESET)
