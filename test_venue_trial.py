import re
import unittest
from collections import Counter

import venue_trial as v


class Seating(unittest.TestCase):
    def test_register(self):
        rows = v.panel()
        self.assertEqual(
            Counter(q["gold"] for q in rows), {"YES": 64, "NO": 64, "UNKNOWN": 32}
        )
        self.assertEqual(len({q["uid"] for q in rows}), 160)
        replies = []
        for q in rows:
            a, b, user = q["user"].splitlines()
            values = dict(map(int, re.findall(r"\d+", line)) for line in (a, b))
            self.assertEqual(len(values), 2)
            room, limit = map(int, re.findall(r"\d+", user))
            answer = "UNKNOWN"
            if room in values:
                ok = values[room] < limit if "fewer" in user else values[room] >= limit
                answer = "YES" if ok else "NO"
            self.assertEqual(q["gold"], answer)
            replies.append({"uid": q["uid"], "answer": answer, "tokens": 2})
        totals = v.t.score(replies, v.MODE, questions=rows)
        self.assertEqual(
            [
                totals[a]
                for a in ("known", "missing", "all", "number", "reverse", "stable")
            ],
            [128, 32, 16, 64, 64, 64],
        )
        self.assertEqual(len(list(v.jobs())), len(v.FILES) - 1)
        self.assertEqual(
            {j.marker for j in v.jobs()},
            {v.marker(k) for k in v.FILES if k != "teacher"},
        )
