import re
import unittest
from collections import Counter

import criterion_trial as t


class Decisions(unittest.TestCase):
    def test_independent_key(self):
        cases = t.panel()
        self.assertEqual(
            Counter(q["gold"] for q in cases), {"YES": 64, "NO": 64, "UNKNOWN": 32}
        )
        for q in cases:
            *lines, prompt = q["user"].splitlines()
            num = re.search(r"unit (\d+)", prompt)[1]
            active = [s for s in lines if s.startswith("Unit " + num + ".")]
            if not active:
                self.assertEqual(q["gold"], "UNKNOWN")
                continue
            x, limit = [
                float(re.search(r"\d+\.\d+", s)[0]) for s in (active[0], prompt)
            ]
            test = (
                x >= limit
                if "at least" in prompt or "no less than" in prompt
                else x < limit
            )
            self.assertEqual(q["gold"], "YES" if test else "NO")
        answers = [{"uid": q["uid"], "answer": q["gold"], "tokens": 2} for q in cases]
        data = t.score(answers, "direct")
        self.assertEqual(
            [
                data[k]
                for k in ("known", "missing", "reverse", "number", "stable", "all")
            ],
            [128, 32, 64, 64, 64, 16],
        )
        for row in answers:
            row["answer"] = "YES"
        data = t.score(answers, "direct")
        self.assertEqual(
            [
                data[k]
                for k in ("known", "missing", "reverse", "number", "stable", "all")
            ],
            [64, 0, 0, 0, 32, 0],
        )
        answers[0]["uid"] = "wrong"
        self.assertRaises(ValueError, t.score, answers, "direct")

    def test_paired_attrition(self):
        questions = t.panel()
        a, b, c = [q["uid"] for q in questions if q["hit"] is not None][:3]
        d, e, f = [q["uid"] for q in questions if q["hit"] is None][:3]
        self.assertEqual(
            t.retention({a, b, c, d, e}, {a, b, f}), [2, 1, 0, 0, 2, 1]
        )

    def test_schedule(self):
        jobs = list(t.jobs("direct")) + list(t.jobs("deliberating"))
        intermediate = list(t.jobs("direct", ancestors=True))
        self.assertFalse(list(t.jobs("deliberating", ancestors=True)))
        self.assertEqual(
            {job.marker for job in intermediate},
            {t.marker(k, "direct") for k in t.ANCESTORS},
        )
        for k, job in zip(t.ANCESTORS, intermediate, strict=True):
            self.assertIn(k, t.p.quick.FILES)
            self.assertIn(t.p.quick.marker(k), job.requires)
        self.assertEqual(set(t.PARENTS), set(t.FILES) - {"teacher", t.e.TRAINED})
        self.assertLessEqual(set(t.PARENTS.values()), set(t.FILES))
        jobs.extend(intermediate)
        self.assertEqual(len(jobs), len({j.marker for j in jobs}))
        self.assertTrue(
            all(
                t.marker("teacher", "deliberating") in j.requires
                for j in t.jobs("deliberating")
            )
        )
