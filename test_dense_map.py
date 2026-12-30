"""Causal intervention design, strict replication and independent controls."""

import unittest
from itertools import pairwise

import dense_map_report as report
import dense_select as s

m = s.m
t = m.t
d = m.d


class CorrectionMap(unittest.TestCase):
    def test_complete_layer_interventions(self):
        self.assertEqual(len(m.MASKS), 56)
        self.assertEqual(m.MASKS[:1], m.MASKS[-1:])
        self.assertEqual(m.MASKS[27], m.MASKS[-2])
        for i in range(26):
            self.assertEqual(m.MASKS[i + 1], 1 << i)
            self.assertEqual(m.MASKS[i + 28], m.FULL ^ (1 << i))
        self.assertRaises(ValueError, m.mask, [0, 1, 0])
        self.assertRaises(ValueError, m.mask, [26])

    def test_choice_recovers_known_effects(self):
        vals = [(i - 12) / 100 for i in range(26)]
        stats = [
            ([2 - sum(vals[i] for i in range(26) if mask & (1 << i))] * 8, [0] * 8)
            for mask in m.MASKS
        ]
        effects = m.effects(stats)
        for i, pair in enumerate(effects):
            for diffs in pair:
                self.assertAlmostEqual(sum(diffs) / 8, vals[i])
        chosen = m.selection(stats)
        self.assertEqual(report.consistency(stats, stats), (8, 1.0))
        inverted = [([-x for x in losses], hits) for losses, hits in stats]
        self.assertEqual(report.consistency(stats, inverted), (0, -1.0))
        self.assertEqual(chosen["top"], list(range(18, 26)))
        self.assertEqual(chosen["bottom"], list(range(8)))
        plans = s.plans(chosen)
        high, low, random, matched = map(plans.get, d.SUBSETS)
        self.assertEqual(set(high), set(matched))
        self.assertEqual(set(high.values()), {0})
        self.assertEqual(set(matched.values()), {1})
        self.assertFalse(set(high) & set(low))
        for group in high, low, random, matched:
            self.assertEqual(len(group), 16)
            self.assertNotIn(d.bits.VOCAB, group)
        self.assertRaises(ValueError, s.plans, {**chosen, "top": chosen["bottom"]})

    def test_reports_both_replays_and_correct_targets(self):
        y = m.point(False, [0, 1, 2, 3, 4], [5, 6, 7, 2], 0, 2)
        self.assertEqual(y, [0, [0, 1, 2, 3, 4, 5, 6], 4, 5, 7])
        rows = [y] * 64
        line = "0" + " 5 1.0 7 0.5" * 64
        sample = m.decode(line)
        data = [[k, sample[1]] for k in m.MASKS]
        res = m.validate(data, rows, m.MASKS)
        self.assertEqual(res[0], ([0.75] * 8, [16] * 8))
        for j in (-1, -2):
            bad = list(data)
            bad[j] = [data[j][0], [[1, 0.5]] * 128]
            self.assertRaises(ValueError, m.validate, bad, rows, m.MASKS)
        self.assertRaises(ValueError, m.decode, line[:-4])
        self.assertRaises(ValueError, m.decode, line.replace("0.5", "nan"))
        self.assertRaises(ValueError, m.decode, line.replace(" 7 ", " 131072 "))

    def test_independent_reader_has_no_call_to_edit_tensors(self):
        text = s.reader_source().split("int main(")[-1]
        self.assertNotIn(".write(", text)
        self.assertNotIn(".load(", text)
        self.assertIn("Physical replay only", text)

    def test_jobs(self):
        import campaign

        plan = list(campaign.plan())
        jobs = {j.key: j for j in plan}
        self.assertEqual(len(plan), len(jobs))
        for j in [m.job("fit"), m.job("check"), *s.early(), *s.later()]:
            self.assertEqual(jobs[j.key], j)
        self.assertIn(m.CHOICE, m.job("check").requires)
        self.assertEqual(t.model(d.BACK), t.model(d.PACKED))
        for mode in t.MODES:
            for a, b in pairwise(s.ORDER):
                self.assertIn(t.marker(a, mode), s.job(b, mode).requires)
            self.assertIn(t.marker(d.PACKED, mode), s.job(d.BACK, mode).requires)
            self.assertIn(m.marker("check"), s.job(s.ORDER[0], mode).requires)
