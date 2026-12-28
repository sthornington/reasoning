"""Verify loss accounting, invalid distractors and prerequisite ordering."""

import unittest
from pathlib import Path
from unittest.mock import patch

import month_stages as s


def case(count):
    choices = [v for i in range(24) for v in (True, i < count)]
    trial = {
        "pair": "b" * 64,
        "margin": [1 if x else -1 for x in choices],
        "correct": choices,
    }
    return {
        "raw": {**trial, "foil": [not v for v in choices]},
        **{key: trial for key in s.d.SOURCE},
    }


class Stage(unittest.TestCase):
    def test_peak(self):
        self.assertEqual(s.peak([24, 22, 18, 18, 2, 4]), "Cut")
        self.assertEqual(s.peak([24, 20, 16, 20, 23, 23]), "None")
        self.assertEqual(s.peak([20, 20, 21, 21, 21, 23]), "None")
        self.assertEqual(s.peak([24, 20, 18, 18, 22, 2]), "Exchanges")

    def test_verify(self):
        x = case(10)
        s.validate(x)
        x["raw"]["foil"][0] = True
        self.assertRaises(ValueError, s.validate, x)
        x = case(10)
        x["raw"]["margin"][-1] = 1
        self.assertRaises(ValueError, s.validate, x)
        self.assertRaises(ValueError, s.validate, {"raw": case(10)["raw"]})

    def test_report(self):
        data = {
            name: {p: case(n) for p in s.m.PANELS}
            for name, n in zip(s.arms, (24, 22, 18, 18, 2, 4), strict=True)
        }
        with (
            patch.object(s, "marker", Path(__file__)),
            patch.object(s, "config", return_value={}),
            patch.object(s, "read", return_value={}),
            patch.object(s, "verify", return_value=data),
        ):
            rows = s.report()
        self.assertIn(
            "| original | Cut | 24 | 0 | 0 | 2 | 0 | 16 | 22 | -0.833 | +0.000 | +0.000 | 0 | 0 |",
            rows,
        )
        self.assertIn(
            "| repeat | Exchanges | 24 | 0 | 0 | 4 | 2 | 0 | 20 | -0.667 | +0.000 | +0.000 | 0 | 0 |",
            rows,
        )

    def test_jobs(self):
        import campaign

        jobs = list(campaign.plan())
        job = s.job()
        pos = {j.marker: i for i, j in enumerate(jobs)}
        self.assertEqual(jobs[pos[s.marker]], job)
        for dep in job.requires:
            self.assertLess(pos[dep], pos[s.marker])
