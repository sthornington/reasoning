"""Require correct decisions and minimal tool use across three precise boundaries."""

import unittest
from unittest.mock import patch

import cutoff_trial as c


class Cutoffs(unittest.TestCase):
    def setUp(self):
        self.cat = {
            month: {"magnitude": 7.3, "id": "fixture"}
            for month in c.Directory.MONTHS.values()
        }
        self.cases = c.cases(self.cat)

    def test_sealed_groups(self):
        self.assertEqual(len(self.cases), 144)
        self.assertEqual(len(set(c.prompts(self.cases, self.cat))), 144)
        for q in self.cases:
            self.assertEqual(q["threshold"], (73 + q["offset"]) / 10)
            expected = (q["offset"] <= 0) == q["above"]
            self.assertEqual(c.g.e.target(q, self.cat), "YES" if expected else "NO")
            self.assertEqual(q["month"], c.Directory.MONTHS[q["name"]])
            self.assertIn(q["name"], q["others"])

    def test_crossed_decisions(self):
        rows = []
        for q in self.cases:
            calls = [] if q["need"] == "read" else [["web", q["month"], 4]]
            result = c.g.e.target(q, self.cat) + " " + q["card"] + " 7.3"
            rows.append({"uid": q["uid"], "actions": [*calls, ["answer", result, 4]]})
        with (
            patch.object(c, "read", return_value=self.cat),
            patch.object(c, "panel", return_value=self.cases),
        ):
            scores = c.score(rows, "direct")
            for kind in c.NEEDS:
                self.assertEqual(
                    [len(scores[kind][k]) for k in ("wins", "pairs", "flips", "all")],
                    [72, 36, 24, 12],
                )
            self.assertRaises(ValueError, c.score, rows[1:], "direct")
            self.assertRaises(ValueError, c.score, rows[::-1], "direct")
            for v, q in zip(rows, self.cases, strict=True):
                if q["offset"] == 1:
                    answer = v["actions"][-1]
                    answer[1] = (
                        ("YES" if q["above"] else "NO") + " " + q["card"] + " 7.3"
                    )
            scores = c.score(rows, "direct")
            for kind in c.NEEDS:
                self.assertEqual(len(scores[kind]["pairs"]), 24)
                self.assertFalse(scores[kind]["all"])
                self.assertFalse(scores[kind]["flips"])
            i = next(
                i
                for i, q in enumerate(self.cases)
                if q["need"] == "read" and q["offset"] == 0
            )
            rows[i]["actions"].insert(0, ["web", self.cases[i]["month"], 4])
            self.assertEqual(len(c.score(rows, "direct")["read"]["wins"]), 47)

    def test_plan(self):
        import campaign
        import cutoff_report

        plan = list(campaign.plan())
        ids = {j.key: i for i, j in enumerate(plan)}
        self.assertEqual(len(plan), len(ids))
        self.assertEqual(len(set(c.FILES)), len(c.FILES))
        for key in c.FILES[1:]:
            self.assertIn(cutoff_report.source(key), c.FILES)
            a = ids["cutoff-direct-" + key]
            b = ids["cutoff-deliberating-" + key]
            self.assertLess(ids["cutoff-teacher"], a)
            self.assertLess(a, b)
            self.assertIn(c.cm.t.receipt(key), plan[a].requires)
            self.assertIn(plan[a].marker, plan[b].requires)
