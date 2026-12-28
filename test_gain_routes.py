"""Protect held examples and count all competitors for the next command."""

import unittest

import torch

import campaign
import capacity_live as c
import evidence_match_live as live
import gain_routes as r


class Routes(unittest.TestCase):
    def test_uses_stronger_first_token_in_each_action(self):
        h = torch.eye(96, dtype=torch.float64)
        fact = torch.zeros(2, 96, dtype=h.dtype)
        fact[0, ::2] = 3
        fact[1, 1::2] = 3
        groups = [fact, *(torch.zeros_like(fact) for _ in range(3))]
        picked = r.active_heads(h, groups)
        self.assertTrue(torch.equal(picked[1, 0], fact[1]))
        self.assertTrue(torch.equal(picked[2, 0], fact[0]))
        change = r.fit(h, groups)
        self.assertEqual(set(change), set(r.m.ROUTES))
        self.assertLess(change[r.TARGET][0], 0)
        self.assertEqual(change[r.TARGET][48], 0)
        self.assertLess(change[r.COMMON][48], 0)
        self.assertFalse(torch.equal(change[r.SHUFFLED], change[r.TARGET]))
        self.assertTrue(all(v[72:].count_nonzero() == 0 for v in change.values()))
        self.assertRaises(ValueError, r.fit, h[:72], groups)

    def test_include_competitors_and_abstentions(self):
        self.assertEqual(r.action(134, [[3, 4], [6, 7], [7], [0]]), 4)
        ideal = [3, 1, 1, 2] * 12 + [0] * 12 + [2] * 12 + [4] * 24
        self.assertEqual(r.scores(ideal), [24, 24, 12, 12, 12, 0])
        ideal[1], ideal[4], ideal[65] = 0, 4, 1
        self.assertEqual(r.scores(ideal), [23, 23, 10, 12, 11, 1])
        self.assertRaises(ValueError, r.scores, ideal + [3])

    def test_complete_word_and_no_inference_from_unfinished_prefix(self):
        rows = [{"gold": "web"}] * 96
        replies = [
            ("WEB date", 3, True),
            ("FACT A", 3, True),
            ("", 24, False),
            ("WEBdate", 4, True),
        ] * 24
        self.assertEqual(
            live.openings(rows, replies), [[0, 12, 0, 0, 12], [12, 0, 0, 0, 12]]
        )

    def test_job_depends_only_on_frozen_gain_model(self):
        plan = list(campaign.plan())
        self.assertEqual(r.job().requires, (r.g.DONE,))
        self.assertEqual(plan.count(r.job()), 1)
        self.assertLess(plan.index(r.g.job()), plan.index(r.job()))
        for panel in c.PANELS:
            for job in c.jobs(panel, r.m.ROUTES):
                self.assertEqual(plan.count(job), 1)
                self.assertIn(r.DONE, job.requires)
                self.assertLess(plan.index(r.job()), plan.index(job))
