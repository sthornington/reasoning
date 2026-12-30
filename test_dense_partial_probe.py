"""Check causal scoring, withheld summaries and native baselines."""

import unittest
from collections import Counter
from unittest.mock import patch

import dense_partial_probe as d
import dense_partial_trial as trial

t, z = d.t, d.z


class PartialProbe(unittest.TestCase):
    def test_stopping_and_changes(self):
        import dense_partial_report as report

        cases = t.samples(1315)
        actual = [(q.uid, True, False, 32, q.answer) for q in cases]
        native = [(trial.prompt(q).uid, True, True, 745, q.answer) for q in cases]
        s1, c1 = report.availability("120B", cases, actual)
        s2, c2 = report.availability("dual", cases, native)
        self.assertIn("| 120B | structures | 48 | 48 | 0 | 32.0 |", s1)
        self.assertIn("| dual | structures | 48 | 48 | 48 | 745.0 |", s2)
        self.assertIn("| 120B | endings | Change | 8 | 8 | 8 | 8 |", c1)
        self.assertIn("| dual | endings | Equivalent | 16 | 16 | 0 | 16 |", c2)
        self.assertIn("| dual | structures | Stable | 8 | 8 | 0 | 8 |", c2)
        gold = report.groups(cases, [True] * 224)
        other = report.groups(cases, [False] * 97 + [True] * 127)
        rows = report.held_summary(
            gold, {"dual": gold, "swap": other}, {"dual": native, "swap": native}
        )
        self.assertIn("| swap | 127 | 128 | 127 | 1 | 0 | 1 | 128 | 95,360 |", rows)
        with self.assertRaises(ValueError):
            report.availability("dual", cases, native[::-1])
        pred = [q.answer.casefold() for q in cases[:6]]
        pred[0] = ""
        rows = report.contrasts(cases[:6], pred)
        self.assertEqual(
            rows,
            [
                ("Change", 1, 0, 0, 0),
                ("Stable", 1, 1, 0, 1),
                ("Equivalent", 2, 1, 0, 1),
            ],
        )

    def test_new_endings(self):
        cases = t.samples(45855)
        for start in range(t.N, 192, 6):
            items = cases[start : start + 6]
            counts = Counter()
            for direction in (-1, 1):
                goals, donors = z.design(direction, z.SWAP)
                for i, g in enumerate(goals):
                    kind = d.category(i, g)
                    self.assertEqual(
                        items[i].answer != items[g].answer, kind == "change"
                    )
                    self.assertNotEqual(items[donors[i]].answer, items[g].answer)
                    self.assertEqual(
                        kind == "equivalent",
                        {items[g].prefix, items[i].prefix} == {"A", "C"},
                    )
                    counts[kind] += 1
            self.assertEqual(counts, dict.fromkeys(d.CATEGORIES, 4))
        for j in (-1, 1, 3, 6):
            self.assertRaises(ValueError, d.category, 1, j)

    def test_must_protect_each(self):
        good, bad = (0.1, True), (5.0, False)
        cases = {k: [[good, good, bad]] * 32 for k in d.CATEGORIES}
        self.assertFalse(d.verdict(cases))
        cases["change"] = [[bad, good, bad]] * 32
        self.assertTrue(d.verdict(cases))
        cases["stable"][:2] = [[good, bad, bad], [bad, good, good]]
        self.assertEqual(d.counts(cases["stable"])[1][:3], (31, 1, 1))
        self.assertFalse(d.verdict(cases))

    def test_full_answer(self):
        import torch

        owner = torch.arange(12).repeat_interleave(3)
        label = torch.ones_like(owner)
        scores = torch.zeros(len(owner), 2)
        scores[:, 1] = 1.0
        scores[20, 1] = 0
        result = d.trials((scores, (owner, owner, label), None, None))
        import json

        self.assertEqual(result, json.loads(json.dumps(result)))
        self.assertEqual([v for _, v in result], [False] + [True] * 5)
        self.assertGreater(result[0][0], result[1][0])
        self.assertRaises(
            ValueError, d.trials, (scores, (owner * 0, owner, label), None, None)
        )

    def test_native_checks(self):
        cases = [trial.prompt(q) for q in t.samples(45855)]
        self.assertEqual(len({c.uid for c in cases}), 224)
        views = {}
        data = {}
        for i, order in enumerate(trial.p.ORDERS):
            qs = cases[::-1] if i else cases
            views[order] = (None, (qs, [], {}))
            data[order] = {
                "calls": [[1.0, [(8, "closed")] * 224]],
                "rows": [{"uid": q.uid, "length": 8} for q in qs],
            }
        changes = [0] * 224
        data[trial.b.CHANGED]["divergence"] = changes

        def check(doc, plan, qs, games):
            hits = {q.uid: True for q in qs}
            if qs[0] == cases[-1]:
                hits[cases[0].uid] = False
            return hits, None, {k: range(n // 2) for k, n in t.gen.SPLITS.items()}

        with patch.object(trial.live, "check_panel", side_effect=check):
            self.assertRaises(ValueError, trial.check_orders, data, views)
            changes[0] = 1
            self.assertEqual(trial.check_orders(data, views), [False] + [True] * 223)
            changes[0] = 9
            self.assertRaises(ValueError, trial.check_orders, data, views)

    def test_scheduled(self):
        base, *fits = trial.jobs()
        self.assertIn(t.TEACHER, base.requires)
        self.assertIn(z.READY, d.job().requires)
        for job in fits:
            self.assertIn(base.marker, job.requires)
            self.assertIn(z.READY, job.requires)

    def test_summary(self):
        import dense_partial_report as report

        panel = t.samples(51888)
        self.assertIn(report.recall(panel), range(49))
        ok = [True] * 224
        ref = report.groups(panel, ok)
        self.assertEqual([len(ref[k][1]) for k in t.gen.SPLITS], [16, 8, 8, 16])
        ok[0] = ok[3] = ok[96] = ok[192] = False
        new = report.groups(panel, ok)
        self.assertEqual([len(new[k][1]) for k in t.gen.SPLITS], [15, 7, 8, 15])
        self.assertEqual(report.changes({1, 2, 3}, {1, 2, 4}, {2, 3, 5}), (2, 1, 1, 1))
        self.assertRaises(ValueError, report.groups, panel, ok[1:])
        fake = {
            s: {category: [[(1.0, True)] * 3] * 32 for category in d.CATEGORIES}
            for s in d.SPLITS
        }
        rows = report.causal({z.START: fake})
        self.assertEqual(sum(line.startswith("| dual |") for line in rows), 20)
