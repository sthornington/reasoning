"""Adversarial controls for changing the teacher reference without changing a student."""

from unittest import TestCase

import dense_three_budget_teacher as budget
import dense_three_crossed_reason_report as r
from skills_probe import digest

e, d = r.exam, r.data


class TestReference(TestCase):
    def test_identities(self):
        qs = d.questions()
        reference = [(digest((d.s.SYSTEM, q.prompt)), "", 1, False) for q in qs]
        self.assertEqual(len(e.requests(qs, reference)), 1536)
        with self.assertRaises(ValueError):
            e.requests(qs, reference[::-1])
        with self.assertRaises(ValueError):
            e.requests(qs[:-1], reference[:-1])
        with self.assertRaises(ValueError):
            e.requests([qs[0]] * len(qs), [reference[0]] * len(reference))

    def test_controls(self):
        qs = d.questions()
        gold = [[q.uid, q.answer, 1, True, None] for q in qs]
        maps = {
            "direct": r.constant(qs, 1),
            "long": gold,
            "yes": r.constant(qs, 0),
            "no": r.constant(qs, 1),
        }
        old, new = r.measure(qs, maps)
        self.assertIn("| all | answer | 768 | 1536 | 768 | 768 | 0 |", old)
        self.assertIn(
            "| all | answer | yes | 768 | 0 | 768 | 768 | 0 | 768 | 0 | 0 |", new
        )
        self.assertIn("| all | both | no | 0 | 0 | 0 | 384 | 0 | 0 | 0 | 0 |", new)
        self.assertEqual(
            r.counts({0, 1, 5}, {0, 2, 7}, {0, 1, 2, 3}), (4, 2, 2, 1, 1, 1, 1, 1)
        )

    def test_dependencies(self):
        x = e.job()
        self.assertEqual(x.marker, e.stage().marker(e.EXAM))
        self.assertEqual(len(set(e.frozen())), 15)
        self.assertTrue(all(f in x.requires for f in e.frozen()))
        self.assertIn(d.DEST, x.requires)
        self.assertEqual(e.stage().N, 1536)
        self.assertEqual(e.stage().stock, d)
        self.assertNotEqual(e.stage().ROOT, budget.ROOT)
