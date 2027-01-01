import math
import unittest
from unittest.mock import patch

import numpy as np

import dense_three_order_report as report
from skills_probe import digest

s, coach, panel = report.study, report.coach, report.panel


class OrderTests(unittest.TestCase):
    def test_pair_aggregation(self):
        scores = np.eye(3)[[0] * 4 + [1, 1, 2, 2]]
        self.assertEqual(report.summarize(scores.tolist()), (6, 6, 6, 2))
        scores[:, 0] += 5
        self.assertEqual(report.summarize(scores.tolist()), (6, 6, 0, 2))

    def test_reordering_preserves_content(self):
        q = {
            "domain": panel.data.TOPICS,
            "user": "Q\ncard1\ncard2\nobs\nend",
            "gold": "A",
        }
        v = panel.reorder(q)
        self.assertEqual(v["user"], "Q\nobs\ncard1\ncard2\nend")
        v["domain"] += 1
        self.assertEqual(panel.reorder(v)["user"], q["user"])
        self.assertEqual(
            [report.placement(t, a) for t in (0, 1) for a in (0, 1)],
            ["Last", "First", "First", "Last"],
        )
        with self.assertRaises(ValueError):
            panel.reorder(dict(q, domain=0))

    def test_pool_before_softening(self):
        p = np.array([[0.40, 0.20, 0.25, 0.15]] * 4 + [[0.05, 0.75, 0.10, 0.10]] * 4)
        result = s.targets(np.log(p))
        a = np.array([0.4, 0.2, 0.4]) ** (1 / s.TEMP)
        np.testing.assert_allclose(result[s.SOFT][0], a / a.sum())
        np.testing.assert_array_equal(
            result[s.HARD].argmax(axis=1), [0, 0, 0, 0, 1, 1, 2, 2]
        )
        np.testing.assert_allclose(result[s.SHAM], np.roll(result[s.SOFT], 4, axis=0))
        self.assertFalse(np.allclose(result[s.SHAM], result[s.SOFT]))
        with self.assertRaises(ValueError):
            s.targets(p[:-1])

    def test_teacher_integrity(self):
        qs = [{"system": "s", "user": str(i)} for i in range(24)]
        rows = [[digest(("s", q["user"])), 100, *([math.log(0.2)] * 4)] for q in qs]
        self.assertEqual(coach.validate(qs, rows, True), 24)
        with self.assertRaises(ValueError):
            coach.validate(qs, rows[::-1], True)
        rows[0][-1] = float("nan")
        with self.assertRaises(ValueError):
            coach.validate(qs, rows, True)
        rows[0][-1] = 0
        with self.assertRaises(ValueError):
            coach.validate(qs, rows, True)
        with self.assertRaises(ValueError):
            coach.validate(qs, rows[:-1], True)

    def test_teacher_counts_by_action(self):
        self.assertEqual(report.counts([0, 1, 2, 0, 0], {0, 1, 3, 4}), [3, 1, 0])

    def test_isolation(self):
        self.assertEqual(s.study.sessions.engine.ORDER, s.ORDER)
        self.assertNotEqual(
            s.study.sessions.engine.ROOT, s.baseline.sessions.engine.ROOT
        )
        self.assertEqual(s.study.model.EDITS, s.EDITS)
        self.assertEqual(s.study.sessions.COMPARE, s.ORDER)
        self.assertNotEqual(s.trial.PANEL, s.original_trial.PANEL)
        with (
            patch.object(s.original_trial, "inputs", return_value=[[0, 0, 1]] * 384),
            patch.object(panel, "inputs", return_value=[[0, 0, 1]] * panel.N),
        ):
            self.assertEqual(len(s.inputs(s.PANEL)), 768)
        s.inputs.cache_clear()
        jobs = [panel.job(), coach.job()]
        for c in s.f.cap.CUTS:
            jobs.extend((panel.capture_job(c), *s.jobs(c)))
            self.assertEqual(s.head(c, s.BASE), s.baseline.head(c, s.baseline.BASE))
            self.assertNotEqual(s.marker(c), s.baseline.marker(c))
            self.assertIn(s.trial.marker(c), [j.marker for j in jobs])
            self.assertIn(s.study.sessions.engine.marker(c), [j.marker for j in jobs])
        self.assertEqual(len(jobs), 32)
        self.assertEqual(len({j.marker for j in jobs}), 32)
        self.assertEqual(len({j.key for j in jobs}), 32)
