"""Verification of incomplete group handling and measured CPU costs."""

import unittest

import logic_fit as f
import residual_bench as b
from skills_probe import digest


class RecoverLabels(unittest.TestCase):
    def test_complete_pairs_only(self):
        qs = f.g.panel("fit")[:16]

        def answer(i, q):
            done = i in {0, 1, 2, 3, 4, 5, 7, 8, 10, 11, 13, 15}
            return {"uid": q.uid, "finished": done, "answer": q.gold if done else ""}

        replies = [answer(i, q) for i, q in enumerate(qs)]

        def groups(arm):
            return f.training_groups(arm, qs, replies)

        self.assertEqual(len(groups("paired")), 1)
        self.assertEqual(groups("repeat"), 2 * groups("paired"))
        salvage = groups("salvage")
        self.assertEqual(len(salvage), 2)
        self.assertEqual(
            [row[0] for row in salvage[1]], [qs[i].uid for i in [4, 5, 10, 11]]
        )
        self.assertEqual(
            [row[3] for row in salvage[1]], [qs[i].gold for i in [4, 5, 10, 11]]
        )
        replies[4]["answer"] = next(k for k in qs[4].choices if k != qs[4].gold)
        self.assertEqual(groups("salvage")[1][0][3], replies[4]["answer"])
        replies[5]["answer"] = "unrecognized"
        with self.assertRaises(ValueError):
            groups("salvage")
        replies[0], replies[1] = replies[1], replies[0]
        with self.assertRaises(ValueError):
            groups("paired")

    def test_matched_timing(self):
        rows = [
            {
                "file": x,
                "input": "common",
                "count": 31,
                "generated": 16,
                "seconds": 5,
                "peak": 2312,
            }
            for x in b.SEQUENCE
        ]

        def check():
            spec = {"sequence": b.SEQUENCE}
            return b.checked({"rows": rows, "spec": spec, "digest": digest(rows)}, spec)

        self.assertEqual(rows, check())
        rows[-1]["input"] = "different"
        with self.assertRaises(ValueError):
            check()
        rows[-1]["input"] = "common"
        rows[-1]["generated"] = 1
        with self.assertRaises(ValueError):
            check()
        rows.pop()
        with self.assertRaises(ValueError):
            check()

    def test_changes_compare_the_same_questions(self):
        from logic_report import decision_change

        qs = [q.uid for q in f.g.panel("test")]
        self.assertEqual(decision_change(set(), set(qs))[:5], [0, 0, 96, 6, "+100.00"])
        self.assertEqual(
            decision_change(set(qs[::2]), set(qs[1::2]))[:5], [0, 48, 48, 0, "+0.00"]
        )
        self.assertRaises(ValueError, decision_change, set(), {"invalid"})
