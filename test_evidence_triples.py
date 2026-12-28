"""Only matched directions on the same exhibit can form a complete group."""

import unittest

import evidence_triples as e


class Groups(unittest.TestCase):
    def setUp(self):
        self.qs = []
        self.rows = []
        self.scores = {k: set() for k in ("first", "reading", "minimal")}
        for topic in "ab":
            for side in (False, True):
                for cond, action in e.ACTIONS.items():
                    key = (topic, cond, side)
                    self.qs.append(
                        {"name": topic, "above": side, "uid": key, "condition": cond}
                    )
                    self.rows.append({"uid": key, "actions": [[action]]})
                    if cond == "reading":
                        self.scores["reading"].add(key)
                    else:
                        self.scores["first"].add(key)
                        self.scores["minimal"].add(key)

    def test_nested(self):
        def counts():
            return list(map(len, e.groups(self.qs, self.rows, self.scores)))

        self.assertEqual(counts(), [4, 4, 4, 2])
        self.scores["minimal"].remove(("a", "measurement", True))
        self.assertEqual(counts(), [4, 4, 3, 1])
        self.scores["first"].remove(("a", "measurement", True))
        self.scores["reading"].remove(("b", "reading", False))
        self.assertEqual(counts(), [4, 2, 2, 0])
        self.rows[6]["actions"][0][0] = "invalid"
        self.assertEqual(counts(), [3, 2, 2, 0])
        self.rows[0]["actions"][0][0] = "cutoff"
        self.assertRaises(ValueError, counts)

    def test_order(self):
        self.assertRaises(ValueError, e.groups, self.qs, self.rows[::-1], self.scores)
        self.assertRaises(
            ValueError, e.groups, self.qs[:-1], self.rows[:-1], self.scores
        )
        self.assertRaises(ValueError, e.groups, self.qs * 2, self.rows * 2, self.scores)
