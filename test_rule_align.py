"""Regression, independent controls and reporting for the single gate direction."""

import unittest

import torch

import campaign
import rule_align as a
import rule_align_report as r
import rule_align_trial as t


class Alignment(unittest.TestCase):
    def test_rank_one_changes_signed_response_by_one_copy(self):
        g = torch.Generator().manual_seed(654)
        gate = torch.randn(24, 32, generator=g, dtype=torch.double)
        w = torch.randn(32, generator=g, dtype=torch.double)
        updates = w.expand(12, -1)
        new = gate + torch.cat((updates, -updates))
        torch.testing.assert_close(a.direction(new) - a.direction(gate), w)
        self.assertRaises(ValueError, a.direction, gate[:15])

    def test_dual_solution_matches_independent_primal(self):
        gen = torch.Generator().manual_seed(311)
        short, long = torch.randn(2, 16, 11, generator=gen, dtype=torch.double)
        anchors = torch.randn(9, 11, generator=gen, dtype=torch.double)
        gate = torch.randn(24, 11, generator=gen, dtype=torch.double)
        w = a.direction(gate)
        delta = a.solve(short, long, anchors, gate)
        self.assertEqual(set(delta), set(a.METHODS))
        torch.testing.assert_close(
            delta["pooled"], (delta["same"] + delta["opposite"]) / 2
        )
        x = torch.cat((short, anchors, long))
        ridge = a.RIDGE * x.square().sum(1).mean() * torch.eye(11, dtype=torch.double)
        for k in ("same", "opposite"):
            y = short[torch.arange(16) ^ int(k == "opposite")] @ w - long @ w
            expected = torch.linalg.solve(x.T @ x + ridge, long.T @ y)
            torch.testing.assert_close(delta[k], expected)
        self.assertRaises(ValueError, a.solve, short[:-1], long[:-1], anchors, gate)
        short[0, 0] = float("nan")
        self.assertRaises(ValueError, a.solve, short, long, anchors, gate)

    def test_error_separates_preservation_and_alignment(self):
        x = torch.eye(4)
        gate = torch.ones(24, 4)
        changed = gate.clone()
        changed[:12, 2] += 1
        changed[12:, 2] -= 1
        self.assertEqual(a.metrics(x[:2], x[2:], x[:1], gate, changed)[1:], [0, 0])
        self.assertAlmostEqual(
            a.metrics(x[:2], x[2:], x[:1], gate, changed)[0], 2**-0.5
        )

    def test_teacher_and_student_change_in_opposite_directions(self):
        before = ["correct"] * 2 + ["timeout"] * 142
        after = ["timeout"] * 2 + ["correct"] * 4 + ["timeout"] * 138
        cells = [
            v.strip()
            for v in r.decisions("P", "Test", "same", before, after, {0}).split("|")[
                1:-1
            ]
        ]
        self.assertEqual(cells[3:7], ["1", "2", "2", "1"])
        self.assertEqual(cells[-5:], ["1", "0", "1", "0", "1"])

    def test_control_contrast_tracks_disjoint_successes(self):
        control = ["correct"] * 2 + ["timeout"] * 142
        same = ["timeout"] * 2 + ["correct"] * 4 + ["timeout"] * 138
        text = r.matched("P", "Brief", "pooled", {0, 2}, control, same)
        cells = [v.strip() for v in text.split("|")[1:-1]]
        self.assertEqual(cells[3:7], ["1", "2", "2", "1"])
        self.assertEqual(cells[8:10], ["1", "1"])

    def test_fingerprint_omits_timing_only(self):
        x = t.fingerprints("MODE 1 54 6 1\n1 2 1 -\n")
        self.assertEqual(x, t.fingerprints("MODE 1 111 7 1\n1 2 1 -\n"))
        self.assertNotEqual(x, t.fingerprints("MODE 1 54 6 1\n1 3 1 -\n"))

    def test_graph(self):
        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(a.job()), 1)
        for i, k in enumerate(t.FILES):
            job = t.job(k)
            self.assertEqual(jobs.count(job), 1)
            if i:
                self.assertIn(t.marker(t.FILES[i - 1]), job.requires)
        for panel in a.TEST:
            for k in a.METHODS:
                job = t.job(k, panel)
                self.assertEqual(jobs.count(job), 1)
                self.assertIn(t.marker("restore"), job.requires)
        self.assertRaises(ValueError, t.job, "original", "Fourth")
