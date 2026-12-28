"""Check alternatives to the required rule without dropping invalid answers."""

import unittest

import puzzle_errors as p
from skills_probe import Case


class Alternatives(unittest.TestCase):
    def test_count_ties_and_unfinished_answers(self):
        q = Case(
            "logic-0",
            "logic",
            "One of A, B, C, D holds a key. Exactly one of these four statements is true. "
            "The holder is one of [A, B]. The holder is one of [A, C]. "
            "The holder is not one of [A, D]. The holder is one of [D].",
            "D",
        )
        self.assertEqual(p.votes(q), {"a": 2, "b": 2, "c": 2, "d": 1})
        row = {"uid": q.uid, "pred": " B ", "done": True}
        t = p.tally([q], [row], {"logic"})
        self.assertEqual(
            (t["logic"], t["name"], t["correct"], t["maximum"], t["uniform"]),
            (1, 1, 0, 1, 0.75),
        )
        row["done"] = False
        t = p.tally([q], [row], {"logic"})
        self.assertEqual((t["logic"], t["name"], t["maximum"]), (1, 0, 0))
        self.assertFalse(p.tally([q], [row], set()))
        row["uid"] = "mismatch"
        self.assertRaises(ValueError, p.tally, [q], [row], {"logic"})

    def test_letter_order_unambiguous_only(self):
        qs = [
            Case(f"item{i}-0", "riddle", "My tail ... My middle ...", z)
            for i, z in enumerate(["abc", "abb", "abc", "abc"])
        ]
        rows = [
            {"uid": q.uid, "pred": a, "done": True}
            for q, a in zip(qs, ["acb", "abb", "abc", "?"], strict=True)
        ]
        stats = p.tally(qs, rows, {f"item{i}" for i in range(4)})
        self.assertEqual(
            (stats["distinct"], stats["ordered"], stats["swapped"]), (3, 1, 1)
        )
