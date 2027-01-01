"""Threshold pairs are distinct from changing an operand with a fixed cutoff."""

from itertools import pairwise
from unittest import TestCase

import dense_three_boundary_cases as base
import dense_three_stock_report as r

d, f, z, measure = r.stock, r.fit, r.trial, r.pairs


class Stock(TestCase):
    def test_gold(self):
        qs = d.questions()
        self.assertEqual(len(qs), 2304)
        gold = [q.answer for q in qs]
        h = [1 if a == "YES" else -1 for a in gold]
        stats, parts, values = r.tally(qs, gold, h)
        self.assertEqual(stats, [384] * 9)
        self.assertEqual(len(parts["all six"]), 384)
        self.assertEqual(set(values), {(1, -1)})
        text = gold.copy()
        i = next(i for i, q in enumerate(qs) if q.kind == d.MORE)
        text[i] = ""
        probe = r.assess(
            qs, {measure.TEACHER: (gold, None), f.QUIET: (text, h), f.BOTH: (gold, h)}
        )
        self.assertIn(
            "| quiet | 384 | 384 | 384 | 384 | 384 | 383 | 383 | 383 | 383 |", probe
        )
        self.assertIn("| joint-cut | removal | 384 | 384 | 0 | 1 | 0 |", probe)

    def test_no_subtraction(self):
        qs = d.questions()
        bank = {q.uid: q.answer for q in qs}
        answers = [
            bank[q._replace(kind=d.LESS).uid]
            if q.kind in (d.LESS, d.MORE, d.SUBTRACT)
            else q.answer
            for q in qs
        ]
        vals, _, _ = r.tally(qs, answers, None)
        self.assertEqual(vals, [384, 384, 384, 192, 192, 384, 0, 0, 0])

    def test_pair_controls(self):
        qs = base.questions()
        groups = measure.triples(qs)
        gold = [q.answer for q in qs]
        h = [1 if q.answer in ("YES", "A") else -1 for q in qs]
        for g in groups.values():
            vals, signals, hits, full = measure.measure(qs, g, gold, h)
            self.assertEqual(vals, [384, 384, 384, 0, 384])
            self.assertEqual(signals, [384, 384, 2, 2, 2])
            self.assertEqual(hits, full)
        with self.assertRaises(ValueError):
            measure.triples(qs[1:])
        with self.assertRaises(ValueError):
            measure.triples(qs + qs[:1])

    def test_trials(self):
        self.assertIn(f.READY, d.job().requires)
        self.assertEqual(d.reference().N, d.N)
        self.assertEqual(d.reference().LIMIT, 24)
        for panel in z.PANELS:
            jobs = list(z.jobs(panel))
            self.assertEqual(jobs[0].marker, z.marker(panel, f.BASE))
            self.assertEqual(jobs[-1].marker, z.marker(panel, f.RESET))
            self.assertTrue(all(f.READY in j.requires for j in jobs))
            for before, after in pairwise(jobs):
                self.assertIn(before.marker, after.requires)
        self.assertIn(d.READY, next(z.jobs(z.STOCK)).requires)

    def test_signal_targets(self):
        import numpy as np

        qs = base.questions()
        h = np.random.default_rng(2304).normal(size=len(qs))
        teacher = {
            q.uid: measure.oriented(q) * (1 - q.limit) * 0.6
            for q in qs
            if q.code == "word"
        }
        deltas = f.target(qs, h, teacher, 1.0)
        np.testing.assert_allclose(
            deltas,
            f.target([q._replace(answer="ignored") for q in qs], h, teacher, 1.0),
        )
        np.testing.assert_allclose(deltas[:, 2], deltas[:, 0] + deltas[:, 1])
        np.testing.assert_allclose(deltas[:, 3], deltas[:, 0] - deltas[:, 1])
        for group in measure.triples(qs).values():
            for i, j, k in group:
                self.assertAlmostEqual(deltas[j, 1], 0)
                self.assertAlmostEqual(
                    h[i] + deltas[i, 2], 0.6 * measure.oriented(qs[i])
                )
                self.assertAlmostEqual(
                    h[k] + deltas[k, 2], -0.6 * measure.oriented(qs[i])
                )
                self.assertAlmostEqual(deltas[i, 1] + deltas[k, 1], 0)
                self.assertAlmostEqual(deltas[j, 0], deltas[i, 0])
                self.assertAlmostEqual(h[i] + h[k] + deltas[i, 0] + deltas[k, 0], 0)
        teacher.pop(next(uid for uid in teacher if uid[5] == 0))
        with self.assertRaises(ValueError):
            f.target(qs, h, teacher)
