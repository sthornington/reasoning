import unittest
from unittest.mock import patch

import dense_blend_draw_report as report

d = report.d


class ActiveScreen(unittest.TestCase):
    def test_overlap_counts_exact_cases(self):
        scores = {"drift": {2, 3}, "paired": {1, 2, 3}, "shuffle": {2, 3, 5}}
        self.assertEqual(d.screen.overlap(scores, {1, 2, 4}), (2, 4, 1, 1))

    def test_strict_gate_and_reading_identities(self):
        old = {"reading": {1, 2}}
        scores = {a: {"search": set(range(103)), "reading": {1, 2}} for a in d.b.ORDER}
        scores["drift"]["search"].add(103)
        scores["paired"] = {"search": set(range(150)), "reading": {1, 3, 4}}
        self.assertEqual(d.select(scores, old), (*d.CONTROL, "drift"))
        del scores["paired"]
        with self.assertRaises(ValueError):
            d.select(scores, old)

    def test_no_eligible_file(self):
        data = {a: {"search": set(), "reading": set()} for a in d.b.ORDER}
        with self.assertRaises(ValueError):
            d.select(data, data["drift"])

    def test_each_draw_and_stability(self):
        base = {
            "unaided": set(),
            "draw 1": set(),
            "draw 2": set(),
            "games": {99},
            "evidence": {42},
        }
        full = {**base, "draw 1": {1}, "draw 2": {2}, "unaided": {1, 2}}
        self.assertTrue(report.compare(full, base, full, True))
        self.assertFalse(report.compare(full, base, full, False))
        for key in ("draw 1", "draw 2", "games", "evidence"):
            self.assertFalse(report.compare(full, base, {**full, key: set()}, True))

    def test_isolate_paths_and_dependencies(self):
        arms = (*d.CONTROL, "drift", "paired")
        studies = tuple((d.KEY, a) for a in arms)
        with (
            patch.object(d, "listed", return_value=studies),
            patch.object(d, "frozen", return_value={}),
        ):
            d.draw.cache_clear()
            try:
                draw = d.draw()
                self.assertEqual(draw.suite().SEAL, d.SEAL)
                self.assertNotEqual(draw.suite().TEACHER, d.previous.TEACHER)
                self.assertEqual(draw.suite().BUTTONS, d.BUTTONS)
                jobs = list(d.jobs())
                self.assertIn(d.t.tap(d.t.RESTORE), jobs[0].requires)
                self.assertEqual(len(jobs), 4 + len(studies))
                for i, study in enumerate(studies):
                    self.assertEqual(draw.runner().marker(*study), jobs[i + 4].marker)
                    self.assertIn(d.TEACHER, jobs[i + 4].requires)
                    self.assertIn(jobs[i + 3].marker, jobs[i + 4].requires)
            finally:
                d.draw.cache_clear()
