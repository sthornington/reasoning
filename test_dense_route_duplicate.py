import unittest
from unittest.mock import patch

import dense_route_duplicate as d


class Duplicate(unittest.TestCase):
    def test_factorial(self):
        def render(q, history, cat):
            return "rules", repr(
                history
            ) + f"Lookups remaining: {2 - len(history)}. Next action?"

        with patch.object(d.g, "render", render):
            arms = {
                k: d.prompt({"month": "A", "name": "B"}, {}, *z)[1]
                for k, z in d.CONDITIONS.items()
            }
            self.assertEqual(len(set(arms.values())), 4)
            self.assertEqual(
                arms["web"].replace("remaining: 1", "remaining: 0"), arms["zero"]
            )
            self.assertEqual(
                arms["both"].replace("remaining: 0", "remaining: 1"), arms["one"]
            )
            self.assertNotIn("facts", arms["web"])
            self.assertIn("facts", arms["both"])

    def test_strict_rollback(self):
        qs = [{"above": x, "name": "A", "month": "X"} for x in (True, False)]
        old = [[["facts", "A", 1], ["web", "X", 1], ["answer", "Y", 1]]] * 2
        replies = {k: [["answer", "Y", 1], ["answer", "Y", 1]] for k in d.ORDER}
        replies["web"][0] = ["web", "X", 1]
        doc = {"seconds": 1, "buffers": {"m": 1}, "replies": replies}

        def classify(q, a, cat):
            if a[0] == "answer":
                return (0, 1, 1, 1, 1)
            return (1, 0, 0, 0, 0)

        with (
            patch.object(d.e, "score", return_value={"correct": True}),
            patch.object(d, "classify", classify),
        ):
            prev, arms, _ = d.summarize(qs, {}, old, doc)
            self.assertEqual(prev, [2, 0, 2])
            self.assertEqual(arms["both"], [0, 2, 2, 2, 2, 1, 0, 0])
            self.assertEqual(arms["web"], [1, 1, 1, 1, 1, 0, 0, 1])
            replies["again"][0] = ["web", "X", 1]
            with self.assertRaises(ValueError):
                d.summarize(qs, {}, old, doc)

    def test_jobs(self):
        jobs = list(d.jobs())
        self.assertEqual(len({x.marker for x in jobs}), 2)
        for x in jobs:
            self.assertIn(d.TEACHER, x.requires)
            self.assertIn(d.t.tool_marker(x.command[-1], d.j.JOINT), x.requires)
