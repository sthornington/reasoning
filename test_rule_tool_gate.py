"""Check paired directional updates and reporting of the original failures."""

import unittest

import torch

import campaign
import rule_tool_gate as q
import rule_tool_gate_report as report


class GateTest(unittest.TestCase):
    def test_signed_row_changes(self):
        gate = torch.tensor([[2.0, 3.0, -4.0]] * 12 + [[-2.0, -3.0, 4.0]] * 12)
        tools, keep = torch.eye(3)[:1], torch.eye(3)[1:]
        delta = q.solve(tools, keep, gate)
        self.assertEqual(delta.shape, gate.shape)
        self.assertTrue(torch.equal(delta[:12], -delta[12:]))
        self.assertEqual(int(torch.linalg.matrix_rank(delta)), 1)
        self.assertAlmostEqual(
            q.measurements(tools, gate, gate + delta)[0],
            2 * q.b.a.RIDGE / (1 + q.b.a.RIDGE),
        )
        self.assertGreater(q.measurements(tools, gate, gate - delta)[0], 3.9)
        for sign in q.METHODS.values():
            self.assertEqual(q.measurements(keep, gate, gate + sign * delta)[1], 0.0)

    def test_invalid_features(self):
        x = torch.eye(3)
        w = torch.ones(24, 3)
        for bad in (x[:0], x[:, :2], x * float("nan"), x):
            self.assertRaises(ValueError, q.solve, bad, x, w)

    def test_recovery_is_paired(self):
        self.assertEqual(
            report.compare(8, {0, 1, 2}, {1, 2, 3, 4}, {0, 2, 3}, {1, 3, 5}),
            [8, 3, 4, 2, 1, 2, 1, 2, 1, 1],
        )
        self.assertRaises(ValueError, report.compare, 1, {0}, {1})

    def test_worker_order(self):
        jobs = list(campaign.plan())
        trial = report.trial
        fit = q.job()
        self.assertEqual(jobs.count(fit), 1)
        for k in q.METHODS:
            for task in ("tools", "logic"):
                job = trial.job(k, task)
                self.assertEqual(jobs.count(job), 1)
                self.assertGreater(jobs.index(job), jobs.index(fit))
                self.assertIn(fit.marker, job.requires)
                self.assertIn(trial.marker(q.mix.BOTH, task), job.requires)
        self.assertRaises(ValueError, trial.job, "quiet", "games")
        self.assertRaises(ValueError, q.path, "combined")
