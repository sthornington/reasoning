"""Regression checks for paired tool and reasoning accounting."""

import unittest
from unittest.mock import patch

import rule_retention as r

task = r.independent.t.task


class Retention(unittest.TestCase):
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
