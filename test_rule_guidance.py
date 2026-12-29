"""Check paired swaps, exact receiving positions, baseline margins and job dependencies."""

import unittest

import torch

import campaign
import guidance_report as report
import rule_guidance as g


class Instruction(unittest.TestCase):
    def test_donors_follow_rules_in_both_directions(self):
        rows = torch.arange(24)
        self.assertTrue(torch.equal(g.donors(rows, False), rows.roll(12)))
        for flip in (False, True):
            taken = g.donors(rows, flip)
            self.assertTrue(torch.equal(g.donors(taken, flip), rows))
            self.assertTrue(((taken % 2 == rows % 2) == (not flip)).all())
            self.assertTrue((taken // 12 != rows // 12).all())

    def test_intervene_replaces_only_last_then_amplifies(self):
        x = torch.arange(24 * 3 * 6, dtype=torch.float32).reshape(24, 3, 6)
        original = x.clone()
        pos = (torch.arange(24), torch.arange(24) % 3)
        take = g.donors(pos[0], True)
        update = g.intervene(pos, [1, 3], 1, [1, 3], take)(None, None, x)
        expect = original.clone()
        for i in range(24):
            expect[i, i % 3, [1, 3]] = original[take[i], take[i] % 3, [1, 3]] * 2
        self.assertTrue(torch.equal(update, expect))
        self.assertTrue(torch.equal(x, original))
        self.assertTrue(
            torch.equal(x, g.intervene(pos, [1, 3], 0, [1, 3], pos[0])(None, None, x))
        )

    def test_all_tokens_and_four_names_differ(self):
        logits = torch.tensor(
            [[1.0, 0.0, -2.0, -3.0, 2.0], [0.0, 1.0, 0.0, -1.0, -1.0]]
        )
        ids = torch.arange(4).repeat(2, 1)
        scores = g.measure(lambda x: x, logits, ids)
        self.assertEqual(scores, [[0, 0, 1.0, 1.0], [0, 1, -1.0, -1.0]])
        valid = [1, 0, 1.0, 1.0]
        rows = [valid] * 142 + [scores[0], valid]
        self.assertEqual(len(report.pairs(rows)), 71)
        self.assertEqual(len(report.pairs(rows, 3)), 72)
        self.assertRaises(ValueError, report.pairs, rows[:-1])

    def test_nearby_and_unique_job(self):
        indices = list(range(6040, 6064))
        other = g.nearby(indices)
        self.assertEqual(len(set(indices + other)), 48)
        self.assertRaises(ValueError, g.nearby, indices[:-1])
        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(g.job()), 1)
        for bench in (g.t.q, g.t.q.previous):
            for name in (bench.r.INTACT, bench.r.BASE):
                self.assertEqual(jobs.count(bench.job(name, 768)), 1)
