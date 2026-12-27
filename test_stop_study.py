"""Test the stopping contrast, its controls, and intervention budget."""

import unittest

from argument_study import WORDS
from research_trial import TOPICS
from stop_map import DEPTH, HEADS, RADIUS, fit, gains, metrics
from stop_study import FRESH, protocol, scores, trials


class StopTests(unittest.TestCase):
    def test_plain_requests_distinguish_name_from_late_stopping(self):
        from stop_report import plain_actions

        rows = [{"uid": q.uid, "text": q.gold, "done": True} for q in trials("fresh")]
        rows[4]["text"] += " 123"
        rows[10]["text"] = rows[10]["text"].replace(" ", "  ")
        rows[16]["text"] = "FACT Missing"
        rows[22]["text"] = "YES"
        rows[28]["done"] = False
        self.assertEqual(
            plain_actions({"rows": rows}),
            {"exact": 43, "extra": 1, "format": 1, "name": 1, "other": 1, "cut": 1},
        )
        with self.assertRaises(ValueError):
            plain_actions({"rows": rows[::-1]})

    def test_counterbalance(self):
        self.assertFalse(set(FRESH) & (set(TOPICS) | set(WORDS)))
        for tag, n in (("fit", 32), ("replicate", 24), ("fresh", 48)):
            qs = trials(tag)
            self.assertEqual(len(qs), 6 * n)
            for j in range(0, len(qs), 6):
                a, b, c, d, p, r = qs[j : j + 6]
                self.assertEqual(a.system.replace("format A", "format B"), b.system)
                self.assertEqual(c.system.replace("format A", "format B"), d.system)
                self.assertEqual(a.gold, d.gold)
                self.assertEqual(a.gold, p.gold)
                self.assertEqual(b.gold, c.gold)
                self.assertTrue(b.gold.startswith(a.gold + " "))
                self.assertTrue(r.gold.startswith(r.prefix + " "))
                self.assertEqual(len({z.user for z in qs[j : j + 5]}), 1)

    def test_always_short(self):
        data = {
            "protocol": protocol("fresh"),
            "rows": [
                {"uid": q.uid, "done": True, "text": q.prefix} for q in trials("fresh")
            ],
        }
        result = scores(data)
        self.assertEqual(
            [sum(col.values()) for col in result.values()], [48, 0, 0, 48, 0, 0]
        )
        for row, q in zip(data["rows"], trials("fresh"), strict=True):
            row["text"] = q.gold
        self.assertTrue(all(scores(data)["all"].values()))

    def test_gain_controls(self):
        import torch

        g = torch.Generator().manual_seed(128)
        raw = torch.randn(32 * 6, DEPTH * HEADS, dtype=torch.float64, generator=g)
        masks, edits = fit(raw)
        self.assertEqual(fit(raw, masks)[1], edits)
        for k, v in edits.items():
            change = (gains(v, "cpu") - 1).flatten().double()
            self.assertAlmostEqual(float(change.norm()), RADIUS, 5)
            if k == "stop":
                end, more, plain, _cite = metrics(raw @ change).mean(0)
                self.assertGreater(end - more + plain, 0)
        self.assertNotEqual(edits["stop"], edits["stopearly"])
        test = torch.arange(6, dtype=torch.float32)
        torch.testing.assert_close(metrics(test), torch.tensor([[1.5, 1.5, 4, 5]]))


class CitationTests(unittest.TestCase):
    def test_choices_and_citations_are_counted_separately(self):
        from evidence_policy import Decision
        from policy_report import citation_diagnostics

        qs = [
            Decision(
                "x-0-found-0",
                "found",
                "test",
                "A 32, B 56. New report 413. A 75, B 65.",
                "A 413",
            ),
            Decision(
                "x-0-found-1",
                "found",
                "test",
                "A 32, B 56. New report 413. A 55, B 65.",
                "B 413",
            ),
        ]
        rows = [
            {"uid": q.uid, "text": text, "done": True}
            for q, text in zip(qs, ("A 75", "B 413"), strict=True)
        ]
        totals = citation_diagnostics(qs, rows)
        self.assertEqual(
            [totals[k] for k in ("winner", "value", "citation", "exact", "switch")],
            [2, 1, 1, 1, 1],
        )
        rows[0]["done"] = False
        self.assertEqual(citation_diagnostics(qs, rows)["switch"], 0)
        with self.assertRaises(ValueError):
            citation_diagnostics(qs[:1], rows[:1])
