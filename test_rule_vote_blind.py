import re
import unittest
from decimal import Decimal

import rule_vote_blind as b


class BalancedTransfer(unittest.TestCase):
    def test_citation_changes_are_separate_from_switches(self):
        original = [["NO 111 2.0", 9, True]] * 864
        edited = list(original)
        edited[2] = ["NO 222 2.0", 9, True]
        edited[5] = ["YES 111 2.0", 9, True]
        self.assertEqual(
            b.changes(original, edited, {2, 3}, {3, 5}),
            [2, 1, 0, 1, 0, 1, 0, 1, 0, 0],
        )
        self.assertRaises(ValueError, b.changes, original, edited, {0}, set())

    def test_disjoint_records_balanced_by_station(self):
        questions = b.cases()
        old = b.fin.cases() + b.h.u.cases() + b.h.third()
        existing = "\n".join(q[1] for q, _ in old)
        self.assertFalse({g[1] for _, g in questions} & {g[1] for _, g in old})
        for i, ((system, text), (answer, code, value)) in enumerate(questions):
            self.assertNotIn(text.split("'s")[0].split("station ")[1], existing)
            self.assertIn("Card " + code + ".", text)
            self.assertIn(b.SUBJECTS[i % 36 // 12], system)
            self.assertIn(value + ".\nLookups", text)
            cut = Decimal(re.search(r"(\d+\.\d)\?", text)[1])
            self.assertEqual(Decimal(value) - cut, Decimal((i % 12 // 4) - 1) / 5)
            self.assertEqual(cut >= 10, bool(i // 36 % 2))
            lower = any(
                phrase in text.split("\n")[0] for phrase in ("below", "lower than")
            )
            self.assertEqual(answer == "YES", (Decimal(value) < cut) == lower)
        for j in range(0, len(questions), 12):
            self.assertEqual(sum(g[0] == "YES" for _, g in questions[j : j + 12]), 6)

    def test_verdict_alone_fails(self):
        perfect = [[" ".join(g), 9, True] for _, g in b.cases()]
        self.assertEqual(
            b.metrics(perfect, "direct"), (set(range(864)), set(range(72)))
        )
        perfect[0] = [perfect[0][0].split()[0], 1, True]
        a, g = b.metrics(perfect, "direct")
        self.assertEqual(len(a), 863)
        self.assertNotIn(0, g)
        self.assertRaises(ValueError, b.metrics, perfect[1:], "direct")

    def test_matched_files_and_order(self):
        import campaign

        jobs = list(campaign.plan())
        plan = {j.key: i for i, j in enumerate(jobs)}
        self.assertEqual(len(plan), len(jobs))
        for task in (*b.jobs(), *b.diagnostic_jobs(), b.teacher_job()):
            self.assertEqual(jobs[plan[task.key]], task)
        for s in b.c.STUDIES:
            controls = b.diagnostics(s)
            second = b.job(s, s.original.reset)
            self.assertEqual(b.files(s, s.original.reset), b.files(s, s.PARENT))
            for key in controls[:2]:
                self.assertIn(b.marker(s.reset), b.job(s, key).requires)
                self.assertIn(b.marker(key), second.requires)
                self.assertEqual(b.files(s, key)[0], s.original.model(key))
            reset = b.job(s, s.reset)
            self.assertEqual(b.files(s, s.reset), b.files(s, s.PARENT))
            for k in b.arms(s)[1:-1]:
                self.assertIn(b.marker(k), reset.requires)
                self.assertIn(b.marker(s.PARENT), b.job(s, k).requires)
                self.assertNotEqual(b.files(s, s.PARENT), b.files(s, k))
                self.assertLess(plan[b.job(s, s.PARENT).key], plan[b.job(s, k).key])
