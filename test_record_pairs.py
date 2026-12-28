import unittest

import record_pairs as p


class Refresh(unittest.TestCase):
    def setUp(self):
        self.questions, self.records = [], []
        for name in ("a", "b"):
            for direction in (True, False):
                for kind in ("reading", "mismatch"):
                    key = (name, kind, direction)
                    q = {
                        "name": name,
                        "above": direction,
                        "q": name,
                        "condition": kind,
                        "month": "x",
                        "others": ["a", "b"],
                        "observation": "x" if kind == "reading" else "y",
                        "uid": key,
                    }
                    self.questions.append(q)
                    self.records.append(
                        {
                            "uid": key,
                            "actions": [["answer" if kind == "reading" else "web"]],
                        }
                    )
        self.scores = {
            "first": {
                ("a", "mismatch", True),
                ("a", "mismatch", False),
                ("b", "mismatch", True),
            },
            "minimal": {("a", "mismatch", True), ("a", "mismatch", False)},
            "reading": {("a", "reading", False), ("b", "reading", True)},
        }

    def test_identity_and_orientation(self):
        counts, wins = p.paired(self.questions, self.records, self.scores)
        self.assertEqual(counts, [3, 2, 0, 2, 1, 0])
        self.assertEqual(wins, {("a", False)})
        self.scores["reading"].add(("a", "reading", True))
        self.assertEqual(
            p.paired(self.questions, self.records, self.scores)[0], [3, 2, 0, 3, 2, 1]
        )

    def test_unnecessary_call_cannot_earn_reading_credit(self):
        self.records[0]["actions"] = [["web"]]
        self.assertEqual(p.paired(self.questions, self.records, self.scores)[0][2], 1)
        self.scores["reading"].add(("a", "reading", True))
        self.assertRaises(
            ValueError, p.paired, self.questions, self.records, self.scores
        )

    def test_reject_different_card_order_and_missing_record(self):
        self.assertRaises(
            ValueError, p.paired, self.questions[:-1], self.records[:-1], self.scores
        )
        self.questions[0]["others"].reverse()
        self.assertRaises(
            ValueError, p.paired, self.questions, self.records, self.scores
        )
