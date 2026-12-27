"""Matched item ordering, request location and phrasing across original projects."""

import unittest
from collections import Counter

import measurement_order as m


class PresentationTests(unittest.TestCase):
    def test_matched_factors(self):
        panel = m.tasks()
        self.assertEqual(len(panel), 1152)
        self.assertEqual(
            Counter((call, req) for _, call, _, req, _, _ in m.selected()),
            {(a, b): 24 for a in (0, 1) for b in (0, 1)},
        )
        original = {q.user: q.uid for q in m.panel("test")}
        self.assertEqual(len({q.user for q in panel} & original.keys()), 96)
        for i, q in enumerate(panel):
            cell = i // 96
            _, lead, first = m.CELLS[cell]
            other = panel[(cell ^ 1) * 96 + i % 96]
            self.assertEqual(q.gold, other.gold)
            self.assertEqual(Counter(q.user), Counter(other.user))

            def location(item, which):
                import re

                return re.search(rf"\b{which} [0-9]+", item.user).start()

            self.assertEqual(location(q, "A") < location(q, "B"), first == "A")
            a, b, limit = q.user.splitlines()
            self.assertEqual(
                (a, b, limit),
                tuple(reversed(panel[(cell ^ 2) * 96 + i % 96].user.splitlines()[:2]))
                + (limit,),
            )
            self.assertEqual("higher" in a or "lower" in a, lead == "Question")
            if q.user in original:
                self.assertEqual(q.uid.split("-", 1)[1], original[q.user])

    def test_pair_scoring(self):
        def record(q):
            return {"uid": q.uid, "done": True, "text": q.gold, "tokens": 3}

        rows = [record(q) for q in m.tasks()]
        ref = {q.user: record(q) for q in m.panel("test")}
        scores, control = m.outcomes(rows, ref)
        self.assertEqual(control, 96)
        for entry in scores.values():
            self.assertEqual(len(entry["flip"] & entry["fixed"]), 24)
            self.assertEqual(entry["repeat"], 0)
        rows[0]["text"] = rows[2]["text"]
        rows[1]["text"] = "U 7"
        scores, _ = m.outcomes(rows, ref)
        self.assertEqual(len(scores[m.CELLS[0]]["flip"]), 23)
        self.assertEqual(scores[m.CELLS[0]]["repeat"], 1)
        self.assertEqual(len(scores[m.CELLS[0]]["fixed"]), 23)
        with self.assertRaises(ValueError):
            m.outcomes(rows[::-1], ref)

    def test_producers(self):
        from campaign import plan

        schedule = list(plan())
        for job in m.jobs():
            self.assertEqual(schedule.count(job), 1)
