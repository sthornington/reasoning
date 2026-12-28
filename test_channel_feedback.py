import unittest

import torch

import campaign
import capacity_live
import channel_feedback as c


class Feedback(unittest.TestCase):
    def test_one_cut_corrects_an_earlier_error(self):
        x = torch.ones(3, 3)
        w = torch.tensor([[1.0, 2.0, 3.0]])
        initial = [1, 2]
        same = torch.full((3, 1), 3.0)
        chosen, info = c.choose(x, w, same, initial)
        self.assertEqual(chosen.tolist(), [0, 1])
        self.assertAlmostEqual(info["before"], 12)
        self.assertAlmostEqual(info["after"], 0)
        local, _ = c.choose(x, w, c.target(same, c.LOCAL, None), initial)
        self.assertEqual(local.tolist(), initial)

    def test_replay_and_true_squared_error(self):
        gen = torch.Generator().manual_seed(989)
        for n in (13, 42):
            x = torch.randn(32, n, generator=gen)
            w = torch.randn(7, n, generator=gen)
            d = torch.randn(32, 7, generator=gen) * 4
            initial = list(range(n // 2))
            chosen, info = c.choose(x, w, d, initial)
            self.assertEqual(c.j.replay(initial, info["steps"], n), chosen.tolist())
            self.assertLessEqual(info["after"], info["before"])
            for ids, k in [(initial, "before"), (chosen, "after")]:
                expected = float((d - x @ w.T + x[:, ids] @ w[:, ids].T).square().sum())
                self.assertAlmostEqual(info[k] / expected, 1, places=5)
            self.assertRaises(ValueError, c.choose, x, w, d, initial + [initial[0]])
            self.assertRaises(ValueError, c.choose, x, w, d[:1], initial)

    def test_rotation_preserves_block_and_side(self):
        perm = c.t.permute()
        data = torch.arange(200).view(200, 1)
        moved = c.target(data, c.ROTATE, perm)
        self.assertTrue(torch.equal(data % 2, moved % 2))
        self.assertTrue(torch.equal(data[:128] // 8, moved[:128] // 8))
        self.assertTrue(
            torch.equal((data[128:] - 128) // 24, (moved[128:] - 128) // 24)
        )
        self.assertTrue((moved != data).all())
        self.assertRaises(ValueError, c.target, data, c.ROTATE, list(range(200)))
        self.assertRaises(ValueError, c.target, data, c.ROTATE, [0] * 200)
        self.assertRaises(ValueError, c.target, data, "other", perm)

    def test_frozen_reduction_runs_before_all_panels(self):
        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(c.job()), 1)
        self.assertEqual(c.job().requires, (c.j.DONE,))
        for panel in capacity_live.PANELS:
            for task in capacity_live.jobs(panel, c.m.FEEDBACK):
                self.assertEqual(jobs.count(task), 1)
                self.assertLess(jobs.index(c.job()), jobs.index(task))
                self.assertIn(c.DONE, task.requires)
                if panel != "direct":
                    self.assertIn(task.marker.with_name("direct.json"), task.requires)
