"""Verify landmark balance, calibration sample identity and the physical controls."""

import unittest
from collections import Counter

import torch

import campaign
import capacity_live
import channel_coverage as c


class Coverage(unittest.TestCase):
    def test_balance(self):
        assignment = c.assignment()
        self.assertEqual(assignment, c.assignment())
        self.assertNotEqual(assignment, c.assignment(c.SEED + 1))
        self.assertEqual(assignment[::2], assignment[1::2])
        self.assertEqual(Counter(assignment[:128]), Counter({k: 8 for k in range(16)}))
        self.assertEqual(set(Counter(assignment[128:]).values()), {4, 6})
        self.assertEqual(len(assignment), 200)

    def test_actual_row_counts_and_no_padding(self):
        ends = torch.arange(136) % 30 + 128
        idx = torch.cat([torch.arange(64), torch.arange(136)])
        pos = torch.cat([ends[:64] - 25, ends])
        (rows, cols), overlap = c.sample((idx, pos))
        self.assertTrue(torch.equal(rows, idx))
        self.assertTrue((cols <= ends[rows]).all())
        self.assertEqual(len(set(zip(rows.tolist(), cols.tolist()))), 200)
        self.assertEqual(
            ((ends[rows] + 1) * (torch.tensor(c.assignment()) + 1) // 16 - 1).tolist(),
            cols.tolist(),
        )
        self.assertLess(overlap, 200)
        self.assertRaises(ValueError, c.sample, (idx.flip(0), pos))
        self.assertRaises(ValueError, c.sample, (idx, ends[idx]))

    def test_task_order_and_dependencies(self):
        work = list(campaign.plan())
        self.assertEqual(len({j.marker for j in work}), len(work))
        job = c.job()
        self.assertEqual(work.count(job), 1)
        self.assertIn(c.s.DONE, job.requires)
        for panel in capacity_live.PANELS:
            jobs = list(capacity_live.jobs(panel, c.m.COVERAGE))
            self.assertEqual(len(jobs), 2)
            for j in jobs:
                self.assertIn(job.marker, j.requires)
                self.assertGreater(work.index(j), work.index(job))
