"""Causal comparisons require the same panel, width and intact reference."""

import unittest
from unittest.mock import patch

import campaign
import rule_width as w
import rule_width_report as report


class WidthTests(unittest.TestCase):
    def test_paired_physical_controls(self):
        jobs = list(campaign.plan())
        seen = set()
        for panel, bench in w.PANELS.items():
            for code, (n, _) in w.VARIANTS.items():
                task = w.job(panel, code)
                self.assertEqual(jobs.count(task), 1)
                self.assertNotIn(task.marker, seen)
                seen.add(task.marker)
                self.assertEqual(task.requires, (bench.INPUTS, w.slots.done(n)))
                self.assertEqual(task.command[-3:], ("rule_width.py", panel, code))
                self.assertEqual(
                    task.command[:-3], bench.job(w.q.r.INTACT, 768).command[:-3]
                )
        self.assertEqual(len(seen), 8)
        self.assertRaises(ValueError, w.job, "Fourth", "anchor14")
        self.assertRaises(ValueError, w.job, "Fifth", "raw24")

    def test_controls_keep_policy_and_validate_dimensions(self):
        info = {"widths": [6144] * 26, "bytes": 42, "parameters": 123, "sha256": "cut"}
        raw = w.slots.SIZES[24]
        params = {
            "model": "parent",
            "role": w.q.r.INTACT,
            "controller": [2, 3],
            "inputs": "prompts",
            "budget": 768,
        }
        with (
            patch.object(w.slots, "checked", return_value={"files": {raw: info}}),
            patch.object(w.slots, "base_path") as path,
            patch.object(w.q.s, "plan", side_effect=lambda *_: dict(params)),
            patch.object(w.live, "checksum", return_value="server"),
        ):
            path.return_value.stat.return_value.st_size = 42
            cfg, _ = w.plan("Fourth", "raw24")
            self.assertEqual(cfg["model"], "cut")
            self.assertEqual(cfg["role"], raw)
            for key in ("inputs", "budget", "controller"):
                self.assertEqual(cfg[key], params[key])
            info["widths"][1] -= 256
            self.assertRaises(ValueError, w.plan, "Fourth", "raw24")

    def test_equal_totals_can_hide_distinct_errors(self):
        teacher = {1, 2, 3, 4, 5}
        intact = {1, 2, 3}
        before = {1, 2, 6}
        after = {2, 4, 7}
        cells = report.contrast(teacher, intact, before, after)
        self.assertEqual(cells[:2], [2, 2])
        self.assertEqual(cells[3:6], [1, 1, 1])
        self.assertEqual(cells[-2:], [1, 2])
        self.assertRaises(ValueError, report.contrast, teacher, intact, before, {72})

    def test_fitted_and_sorted_have_same_width_references(self):
        self.assertEqual(report.REFERENCE["fitted"], "raw24")
        for n in (19, 24):
            self.assertEqual(report.REFERENCE[f"anchor{n}"], f"raw{n}")
            self.assertEqual(report.REFERENCE[f"raw{n}"], "intact")
