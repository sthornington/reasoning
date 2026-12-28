"""Action diagnostics must preserve deployment and original-action identities."""

import unittest
from unittest.mock import patch

import campaign
import capacity_starts as s


class Starts(unittest.TestCase):
    def test_json_arrays_round_trip_as_original_reply_tuples(self):
        raw = [("text", 3, True)]
        saved = {"config": {}, "digest": s.digest(raw), "data": [list(raw[0])]}
        with (
            patch.object(s, "read", return_value=saved),
            patch.object(s, "spec", return_value={}),
            patch.object(s, "evaluate") as evaluate,
        ):
            s.checked(s.codes.CHOSEN)
            evaluate.assert_called_once_with(s.codes.CHOSEN, {}, raw)
            saved["data"][0][1] = 4
            with self.assertRaises(ValueError):
                s.checked(s.codes.CHOSEN)

    def test_invalid_verbs_are_distinct_from_invalid_arguments(self):
        name, other = list(s.g.book.MONTHS)[:2]
        month = s.g.book.MONTHS[name]
        q = {"name": name, "month": month}
        for text, label in [
            ("", "empty"),
            ("read", "case"),
            ("YES", "answer"),
            ("FACT Unknown-Key", "name"),
            ("WEB 0000-00", "month"),
            ("WEB", "arity"),
            ("FACT " + name, "facts right"),
            ("FACT " + other, "facts other"),
            ("WEB " + month, "web right"),
            ("YES 300 7.1", "verdict"),
        ]:
            self.assertEqual(s.classify(q, text, True), label)
        self.assertEqual(s.classify(q, "", False), "limit")

    def test_replay_rejects_missing_or_mistimed_trials(self):
        with patch.object(s, "items", return_value=[None]):
            for trial in ([], [("", 25, True)], [("", 4, False)], [("x", 24, False)]):
                with self.assertRaises(ValueError):
                    s.evaluate("unused", {"budget": 24}, trial)

    def test_replay_follows_original_evaluation(self):
        plan = list(campaign.plan())
        for j in s.jobs():
            self.assertEqual(plan.count(j), 1)
            for dep in j.requires:
                self.assertIn(dep, [p.marker for p in plan[: plan.index(j)]])
