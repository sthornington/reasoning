"""Regression checks for paired tool and reasoning accounting."""

import unittest
from unittest.mock import patch

import rule_retention as r

task = r.independent.t.task


class Retention(unittest.TestCase):
    def test_missing_wrong_and_sufficient_evidence(self):
        qs = r.independent.panel()
        rows = [{"uid": q["uid"], "actions": [["answer", "", 1]]} for q in qs]
        for condition, n in [("card", 3), ("mismatch", 2), ("reading", 1)]:
            group = [v for q, v in zip(qs, rows) if q["condition"] == condition]
            for v in group[:n]:
                v["actions"][0][0] = "web"
            group[n]["actions"][0][0] = "cutoff"
        scores = {"first": {("a", "card", True), ("b", "mismatch", True)}}
        self.assertEqual(r.first_actions(qs, rows, scores), [3, 1, 20, 1, 2, 1])
        self.assertRaises(ValueError, r.first_actions, qs, rows[::-1], scores)

    def test_losses_outside_teacher_and_identical_scores(self):
        self.assertEqual(
            r.retained({1, 2, 3}, {1, 2, 7}, {2, 3, 9}),
            [3, 3, 2, 2, 1, 1, 1, 2],
        )

    def test_individual_reading_keys_do_not_change_catalog_results(self):
        qs = [
            {
                "uid": i,
                "need": "read" if i < 2 else "web",
                "name": "q",
                "condition": "reading" if i < 2 else "card",
                "above": i % 2 == 1,
            }
            for i in range(4)
        ]
        rows = [{"uid": i, "actions": []} for i in range(4)]

        def score(q, *_):
            hit = q["uid"] != 1
            return {"first": hit, "minimal": hit, "correct": hit}

        with (
            patch.object(task, "panel", return_value=qs),
            patch.object(task.e, "score", side_effect=score),
        ):
            old = task.score(rows, "direct", {})
            new = task.score(rows, "direct", {}, keep_reading=True)
            self.assertEqual(new.pop("reading"), {("q", "reading", False)})
            self.assertEqual(old, new)
            self.assertEqual(new["pairs"], {("q", "card")})
            self.assertEqual(new["read"], 1)
