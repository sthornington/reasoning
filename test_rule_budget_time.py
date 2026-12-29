"""Keep both correct members and the stop token inside each time allowance."""

from types import SimpleNamespace
from unittest import TestCase

import rule_budget_time as t


class BudgetTime(TestCase):
    def test_paired_cutoffs(self):
        cases = [
            SimpleNamespace(domain="logic", uid=f"test-{i // 2}-{i}", answer="yes")
            for i in range(4)
        ]
        rows = [
            {
                "domain": q.domain,
                "uid": q.uid,
                "pred": answer,
                "length": n,
                "done": bool(answer),
            }
            for q, (answer, n) in zip(
                cases, [("YES", 768), ("yes", 769), ("no", 35), ("", 2304)], strict=True
            )
        ]
        short = t.outcomes(cases, rows, 768)["logic"]
        long = t.outcomes(cases, rows, 2304)["logic"]
        self.assertEqual(short["pairs"], set())
        self.assertEqual(short["correct"], {cases[0].uid})
        self.assertEqual(long["pairs"], {"test-0"})
        self.assertEqual(long["wrong"], {cases[2].uid})
        self.assertEqual(long["unfinished"], {cases[3].uid})
        self.assertRaises(ValueError, t.outcomes, cases, rows[:-1], 768)
        self.assertRaises(ValueError, t.outcomes, cases[::-1], rows, 768)
        rows[-1]["length"] = 768
        self.assertRaises(ValueError, t.outcomes, cases, rows, 768)

    def test_whole_families_and_dependencies(self):
        cases = t.tasks()
        for d in t.DOMAINS:
            self.assertEqual(sum(k.domain == d for k in cases), 16)
        jobs = list(t.jobs())
        self.assertEqual(len(jobs), len(t.ROLES))
        for role, work in zip(t.ROLES, jobs, strict=True):
            self.assertIn(t.panel.marker(role), work.requires)
            self.assertEqual(t.marker(role), work.marker)
            if role != t.TEACHER:
                self.assertIn(t.marker(t.TEACHER), work.requires)
        self.assertRaises(ValueError, t.marker, "unknown")
