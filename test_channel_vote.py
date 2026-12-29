"""Test teacher contrast derivatives, matched controls and exact packed bytes."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

import campaign
import capacity_live
import capacity_report
import channel_vote as v


class Vote(unittest.TestCase):
    def test_common_token_shift_cancels_and_task_sizes_are_equalized(self):
        x = torch.zeros(6, 1, 2)
        x[:2, 0, 0] = 1.0
        x[2:, 0, 1] = 0.2
        base = v.ranking(x, (1, 2))
        torch.testing.assert_close(base[0, 0], base[0, 1])
        x[::2] += 4
        x[1::2] -= 4
        torch.testing.assert_close(base, v.ranking(x, (1, 2)))
        self.assertRaises(ValueError, v.ranking, x[:-1], (1, 2))
        self.assertTrue((v.ranking(torch.zeros_like(x), (1, 2)) == 0).all())

    def test_derivative_matches_direct_weight_change_at_all_positions(self):
        rng = torch.Generator().manual_seed(812)
        x = torch.randn((4, 5, 8), generator=rng)
        w = torch.randn((3, 8), generator=rng)
        delta = torch.randn((3, 8), generator=rng)
        target = torch.randn((4, 5, 3), generator=rng)
        scales = torch.zeros((4, 4), requires_grad=True)
        before = x @ w.T
        hook = v.route(delta, scales, block=2)
        now = hook(SimpleNamespace(weight=w), (x,), before)
        self.assertTrue(torch.equal(before, now))
        (grad,) = torch.autograd.grad((now * target).sum(), scales)
        for i in range(4):
            edit = torch.zeros_like(delta)
            edit[:, i * 2 : i * 2 + 2] = delta[:, i * 2 : i * 2 + 2]
            expected = ((x @ (w + edit).T - before) * target).sum((1, 2))
            torch.testing.assert_close(grad[:, i], expected, rtol=2e-5, atol=5e-6)

    def test_neighbors_and_odd_exclusion(self):
        selected = v.choose([3.0, 5.0, 888.0, 1.0, 2.0], [2.0, 1.0, 3.0, 6.0, 4.0], 11)
        self.assertEqual(selected["high"], [1, 4])
        self.assertEqual(selected["low"], [0, 3])
        self.assertNotIn(2, selected["random"])
        for ids in selected.values():
            self.assertEqual(len(set(ids) & {0, 1}), 1)
            self.assertEqual(len(set(ids) & {3, 4}), 1)
        self.assertRaises(ValueError, v.choose, [0.0, 1.0], [1.0, -1.0], 17)

    def test_patch_only_allowed_existing_scales(self):
        a = np.arange(3 * 4 * 110, dtype=np.int64).astype(np.uint8).reshape(3, -1)
        b = a.copy()
        b.reshape(3, 4, 110)[:, :, 108:] ^= 1
        out, n = v.splice(a, b, [0, 3], 4)
        self.assertEqual(n, 6)
        expected = a.copy()
        expected.reshape(3, 4, 110)[:, [0, 3], 108:] ^= 1
        np.testing.assert_array_equal(out, expected)
        self.assertRaises(ValueError, v.splice, a, b, [1, 1], 4)
        self.assertRaises(ValueError, v.splice, a, b, [2], 4)
        b[1, 22] ^= 1
        self.assertRaises(ValueError, v.splice, a, b, [0, 3], 4)

    def test_pair_scores_and_dependency_order(self):
        self.assertEqual(v.pairs([2.0, 0.0, 3.0, 4.0, -1.0, -2.0]), {1})
        self.assertRaises(ValueError, v.pairs, [2.0])
        jobs = list(campaign.plan())
        for n in v.slots.SIZES:
            source = v.job(n)
            self.assertEqual(jobs.count(source), 1)
            self.assertLess(jobs.index(v.repair.job(n)), jobs.index(source))
            refs = capacity_report.CONTROLS[v.key(n, "high")]
            self.assertTrue(set(v.sources(n)) <= set(refs))
            for method in v.METHODS:
                for panel in ("direct", "fresh", "repeat", "main"):
                    (job,) = capacity_live.jobs(panel, [v.key(n, method)])
                    self.assertEqual(jobs.count(job), 1)
                    self.assertIn(source.marker, job.requires)
                    self.assertLess(jobs.index(source), jobs.index(job))
