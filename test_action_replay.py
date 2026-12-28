import unittest
from unittest.mock import patch

import action_replay as a


class ReplayTest(unittest.TestCase):
    def test_failure_types(self):
        q = {"name": "Correct"}
        for text, cat in (
            ("FACT Correct", "exact"),
            ("FACT", "missing"),
            ("FACT Correct now", "extra"),
            ("FACT wrong", "off"),
            ("", "verb"),
            ("WEB", "web"),
            ("NO 123 7.0", "answer"),
        ):
            self.assertEqual(a.category(q, text, True), cat)
            self.assertEqual(a.category(q, text, False), "cutoff")

    def test_each_step_independent(self):
        catalog = {
            v: {"magnitude": 7.2, "id": "local"} for v in a.t.book.MONTHS.values()
        }
        with patch.object(a, "read", return_value=catalog):
            blocks = a.stages()
            self.assertEqual(list(map(len, blocks)), [96, 72, 48])
            original = []
            raw = [[], [], []]
            for q, prompt in blocks[0]:
                calls = a.history(q)
                target = a.e.target(q, catalog) + " " + q["card"] + " 7.2"
                actions = [[k, v, 5] for k, v in calls] + [["answer", target, 5]]
                original.append({"uid": q["uid"], "actions": actions})
                for j, (k, v, n) in enumerate(actions):
                    raw[j].append(
                        [
                            {"facts": "FACT ", "web": "WEB ", "answer": ""}[k] + v,
                            n,
                            True,
                        ]
                    )
            a1, s = a.score(raw, original)
            self.assertEqual(a1, {"exact": 72})
            self.assertEqual(
                [s[k] for k in ("changed", "all", "after", "month", "final", "read")],
                [0, 72, 72, 48, 72, 24],
            )
            j = next(j for j, (q, _) in enumerate(blocks[0]) if q["need"] == "both")
            raw[0][j] = ["FACT", 3, True]
            a1, s = a.score(raw, original)
            self.assertEqual([s[k] for k in ("changed", "all", "after")], [1, 71, 72])
            # An extra lookup instead of the final answer is a wrong decision.
            i = next(i for i, (q, _) in enumerate(blocks[1]) if q["need"] == "catalog")
            raw[1][i] = ["WEB " + blocks[1][i][0]["month"], 6, True]
            _, s = a.score(raw, original)
            self.assertEqual(s["final"], 71)
            tuples = [[tuple(r) for r in batch] for batch in raw]
            self.assertEqual(a.response_digest(raw), a.digest(tuples))
            raw[2].pop()
            self.assertNotEqual(a.response_digest(raw), a.digest(tuples))
            self.assertRaises(ValueError, a.score, raw, original)
