"""Physical mapping, control, reload equivalence and placement of tool runs."""

import unittest

import torch

import writer_tools as w


class ToolTransfer(unittest.TestCase):
    def test_cluster_accounting(self):
        target = {("x", 1), ("x", 2), ("y", 2)}
        other = {("x", 1), ("y", 3)}
        self.assertEqual(
            w.contrast(other, target, {("y", 3), ("x", 2)}, ["x", "y"])[:6],
            [2, 1, 1, 1, 1, 0],
        )
        self.assertRaises(ValueError, w.contrast, other, target, set(), ["x"])

    def test_mapping(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(110)
            source = [(torch.rand(8, 12).half(), torch.rand(6, 8).half())]
            ids = [torch.tensor([1, 2, 3, 5, 6, 7])]
            moved = w.gather(source, ids)
            wrong = w.gather(source, ids, 3)
            w.validate_projection(source, moved, ids)
            w.validate_projection(source, wrong, ids, 3)
            self.assertRaises(ValueError, w.validate_projection, source, wrong, ids)
            self.assertTrue(
                torch.equal(moved[0][0].sort().values, wrong[0][0].sort().values)
            )
            self.assertTrue(torch.equal(moved[0][1], wrong[0][1]))

    def test_packed_indices(self):
        idx = w.indices(list(range(9)), 24)
        self.assertEqual(len(idx), 6144)
        self.assertEqual(int(idx[0]), 9 * 256)
        self.assertEqual(int(idx[-1]), w.lift.WIDTH - 1)
        self.assertRaises(ValueError, w.indices, [3] * 9, 24)
        self.assertRaises(ValueError, w.path, 14, "index")

    def test_schedule(self):
        import campaign

        jobs = list(campaign.plan())
        positions = {j.key: i for i, j in enumerate(jobs)}
        self.assertEqual(len(positions), len(jobs))
        for n in w.t.WIDTHS:
            base = w.mapping(n)
            self.assertIn(base, jobs)
            for cat, mode in (
                ("independent", "direct"),
                ("first", "direct"),
                ("independent", "deliberating"),
            ):
                for job in w.jobs(n, mode, cat):
                    self.assertIn(base.marker, job.requires)
                    self.assertLess(positions[base.key], positions[job.key])
                    self.assertEqual(job, jobs[positions[job.key]])
                    self.assertIn(w.t.receipt(job.command[-4]), job.requires)
