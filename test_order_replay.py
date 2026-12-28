"""Confirm reversed card order is the sole intervention and scoring remains strict."""

import unittest
from unittest.mock import patch

import order_replay as r

g = r.g


class OrderReplay(unittest.TestCase):
    def setUp(self):
        self.cat = {
            month: {
                "id": "event",
                "magnitude": 6.5 if int(month[-2:]) in g.book.LOW else 7.6,
            }
            for month in g.book.MONTHS.values()
        }

    def test_only_cards_move(self):
        changed = r.cases()
        self.assertEqual(r.verify(self.cat, changed), r.verify(self.cat, r.cases()))
        for a, b in zip(g.panel(), changed, strict=True):
            self.assertEqual(a["others"], b["others"][::-1])
            self.assertEqual(a["uid"], b["uid"])
        self.assertRaises(ValueError, r.verify, self.cat, g.panel())
        changed[0]["month"] = "unused"
        self.assertRaises(ValueError, r.verify, self.cat, changed)

    def test_full_actions_and_inequalities(self):
        rows = []
        for q in r.cases():
            answer = f"{g.e.target(q, self.cat)} {q['card']} {self.cat[q['month']]['magnitude']}"
            calls = [[k, g.e.keys(q)[k], 3] for k in g.e.NEEDS[q["need"]]]
            rows.append({"uid": q["uid"], "actions": calls + [["answer", answer, 6]]})
        with patch.object(g, "read", return_value=self.cat):
            a = g.score(rows, r.MODE)
            b = g.score(rows, r.MODE, cases=r.cases())
            self.assertEqual(a, b)
            self.assertEqual(r.summary(a, b), [120, 120, 120, 60, 120, 24, 12])
            i = next(i for i, q in enumerate(r.cases()) if q["need"] == "web")
            rows[i]["actions"] = [["invalid", "", 3]]
            b = g.score(rows, r.MODE, cases=r.cases())
            self.assertEqual(r.summary(a, b), [120, 119, 119, 59, 119, 24, 11])

    def test_invalid_diagnostic_never_relaxes_parser(self):
        q = next(x for x in g.panel() if x["need"] == "catalog")
        values = [
            ("FACT " + q["name"].lower(), "case"),
            ("FACT: " + q["name"], "punctuation"),
            ("FACT never", "unknown"),
            ("FACT", "malformed"),
            ("YES", "verdict"),
            ("", "empty"),
            ("string", "other"),
        ]
        for text, label in values:
            self.assertEqual(g.e.parse(text, True, g.book), ["invalid", ""])
            self.assertEqual(r.classify(text, q), label)
        rows = [{"uid": q["uid"], "actions": [["invalid", "", 6]]} for _ in values]
        result = r.audit(
            [q] * len(values), [(text, 6, True) for text, _ in values], rows
        )
        self.assertEqual(result["matched"], len(values))
        self.assertEqual(result["reasons"], dict.fromkeys(r.REASONS, 1))
        self.assertRaises(ValueError, r.validate_diagnostic, {**result, "invalid": 10})
        self.assertRaises(
            ValueError,
            r.validate_diagnostic,
            {**result, "reasons": {"private": len(values)}},
        )

    def test_references_and_direct_only(self):
        for k in r.FILES:
            job = r.job(k)
            self.assertEqual(job.requires, (g.marker(k, "direct"),))
            self.assertNotEqual(job.marker, job.requires[0])
            self.assertRaises(ValueError, r.marker, k, "deliberating")
