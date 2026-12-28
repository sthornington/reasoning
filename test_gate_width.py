"""Structural and paired comparisons for cross-width intervention replays."""

import unittest
from unittest.mock import patch

import gate_trial as t
import gate_width as g


class CrossWidth(unittest.TestCase):
    def test_locked_sites_never_enter_selection(self):
        locked, adjacent = g.FIXED.values()
        self.assertTrue(set(locked).isdisjoint(adjacent))
        self.assertEqual(
            [abs(a - b) for a, b in zip(locked, adjacent, strict=True)], [1] * 4
        )
        arms = list(g.jobs())
        for arm, job in zip(g.ARMS, arms, strict=True):
            self.assertIn(g.h.DONE, job.requires)
            self.assertEqual(job.marker, g.marker(arm))
            for k in g.n.FILES:
                self.assertEqual(g.n.marker(k) in job.requires, arm == "small")
        self.assertTrue(set(g.WIDE) | set(g.SMALL) <= set(t.FILES))

    def test_direction_is_paired(self):
        value = {"groups": 0, "margins": [2.0] * 6}
        panel = dict.fromkeys(["base", "strong", "quiet", "random"], value)
        panel["locked"] = {"margins": [1.0] * 4 + [2.0, 3.0]}
        panel["adjacent"] = {"margins": [0.0, 1.0, 2.0, 3.0, 3.0, 3.0]}
        self.assertEqual(g.contrast(panel)[:6], ["+2.000", 0, "+0.500", 4, "+0.000", 3])

    def test_files_loaded_before_use(self):
        for k in (g.h.PARENT, "native-steps", "map-pair", "answers"):
            with (
                patch.object(t, "spec", return_value={"adapter": "verified"}),
                patch.object(t.t.trial, "adapter", return_value=([], {})) as launch,
                patch.object(t, "save"),
            ):
                t.run(k, "direct")
                self.assertEqual(launch.call_args.kwargs["files"], t.t.adapter_files(k))
        with (
            patch.object(t, "spec", return_value={}),
            patch.object(t.e, "run_student", return_value=([], {})) as launch,
            patch.object(t, "save"),
        ):
            t.run(g.b.BASE, "direct")
            self.assertEqual(launch.call_args.args[0], g.b.BASE)
