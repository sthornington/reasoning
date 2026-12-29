"""Check the protected fit, tool row packet, teacher loss counts and job graph."""

import unittest

import torch

import campaign
import verb_four_report as report
import verb_four_trial as trial

m = trial.fit


class Four(unittest.TestCase):
    def test_signed_projection_preserves_rank_deficient_anchors(self):
        a = torch.tensor([[1.0, 0, 0, 0], [1.0, 0, 0, 0], [0.0, 0, 0, 2.0]])
        x = torch.tensor([[1.0, 1.0, 0, 1], [2.0, 0, 1, 0]])
        y = torch.tensor([1.0, 2.0])
        rank, delta = m.solve(a, x, y)
        self.assertEqual(rank, 2)
        self.assertLess(float((a.double() @ delta["protected"]).abs().max()), 1e-10)
        self.assertGreater(float((a.double() @ delta["plain"]).abs().max()), 0.1)
        self.assertTrue(torch.equal(delta["protected"], -delta["opposite"]))
        self.assertLess(
            float((x.double() @ delta["protected"] - y.double()).abs().max()), 0.02
        )
        self.assertRaises(ValueError, m.solve, torch.eye(4), x, y)
        self.assertRaises(ValueError, m.solve, a, x, -y)

    def test_packet_preserves_base_and_web_row(self):
        a, b, c, d, e = [bytes([i]) * trial.s.STRIDE for i in range(5)]
        packet = a + b + c + d
        self.assertEqual(trial.insert(packet, e), a + b + e + d)
        for v in (a, c, e[:-1]):
            self.assertRaises(ValueError, trial.insert, packet, v)

    def test_losses_separate_from_new_successes(self):
        rows = report.evidence(
            {"both": {1, 2, 3, 4}},
            ("a", "b"),
            {"matched": {1, 2, 7}, "10": {2, 3, 7}},
            {1, 2, 4},
        )
        self.assertEqual(
            rows, ["| a | b | both | 4 | 2 | 2 | 1 | 1 | 3 | 1 | 2 | 0 | 1 |"]
        )

    def test_fit_precedes_all_trajectories_and_has_no_evaluation_dependency(self):
        tasks = list(campaign.plan())
        fit = m.job()
        self.assertEqual(fit.requires, (m.r.marker(24),))
        for method in m.METHODS:
            j = trial.job(method)
            self.assertEqual(tasks.count(j), 1)
            self.assertLess(tasks.index(fit), tasks.index(j))
            self.assertIn(m.DONE, j.requires)
            self.assertNotIn(trial.t.marker("teacher"), j.requires)
