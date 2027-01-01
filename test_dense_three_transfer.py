"""Verify sealed comparisons and scoring of intervention invariance."""

from collections import Counter
from unittest import TestCase

import dense_three_inventory_report as inv
import dense_three_transfer_report as report

d = report.d


class TransferTests(TestCase):
    def test_paired_graph_degree_and_reachability(self):
        ids = tuple("ABCDEFGH")
        for k in ("order", "route"):
            a, b = [d.graph(k, ids, i, True) for i in range(2)]
            self.assertFalse(d.t.reach(a, *ids[:2]))
            self.assertTrue(d.t.reach(b, *ids[:2]))
            if k == "order":
                self.assertTrue(d.t.reach(a, ids[1], ids[0]))
                self.assertEqual(a[:4], b[:4])
                self.assertFalse(set(ids[:2]).intersection(a[-1] + b[-1]))
            else:
                for i in [0, 1]:
                    self.assertEqual(Counter(e[i] for e in a), Counter(e[i] for e in b))
                self.assertEqual(a[:4], b[:4])

    def test_paired_views_and_loss_at_fixed_code(self):
        for seed in [5, 6, 105]:
            qs = d.generate(seed)[d.s.TEST]
            self.assertEqual(len(qs), 1152)
            self.assertEqual(Counter(q.kind for q in qs), {k: 288 for k in d.FAMILIES})
            rows = [[q.uid, q.answer, 2, True, "direct"] for q in qs]
            counts, scores = report.bridge.scoring.score(qs, rows, d.FAMILIES)
            self.assertEqual(counts, [1152, 1152, 1152, 576, 0, 288, 96])
            both = scores["both"]
            self.assertEqual(report.counts(both), [96] * 4 + [0] * 4)
            both.remove(("repeat-words-inventory-1", "ba"))
            both.remove(("repeat-structure-inventory-1", "ab"))
            self.assertEqual(
                report.counts(both, "inventory"), [24, 23, 23, 22, 1, 0, 1, 0]
            )
            self.assertEqual(report.counts(both, "route"), [24] * 4 + [0] * 4)

    def test_distractor_reversal_direction_handles_answer_inversion(self):
        qs = inv.x.generate(655)[d.s.TEST]
        rows = []
        for q in qs:
            low = q.kind.endswith("low")
            ans = d.s.CODES[q.code][int(bool(q.direction) != low)]
            rows.append([q.uid, ans, 2, True, "direct"])
        self.assertEqual(
            inv.irrelevant(qs, rows), {k: [96, 0, 0, 0] for k in ("start", "remove")}
        )
        self.assertRaises(ValueError, inv.irrelevant, qs, rows[::-1])
