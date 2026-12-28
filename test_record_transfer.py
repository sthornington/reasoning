import unittest

import torch

import campaign
import capacity_live
import record_transfer as t


class Readout(unittest.TestCase):
    def test_interaction_excludes_additive_record_and_name(self):
        gaps = [9, 13, 14, 18] * 12
        self.assertEqual(t.d.differences(gaps), [0] * 12)
        gaps[1] += 2
        gaps[2] += 6
        self.assertEqual(t.d.differences(gaps), [4] + [0] * 11)
        self.assertRaises(ValueError, t.d.differences, gaps[:-1])

    def test_transfer_protects_matching_prompts_and_all_controls(self):
        change = t.targets([6, -6] + [1] * 10, [1] * 12)
        self.assertEqual(change[t.MATCH][:8].tolist(), [0, 4, 4, 0, 0, -4, -4, 0])
        self.assertEqual(change[t.REVERSE][:8].tolist(), [4, 0, 0, 4, -4, 0, 0, -4])
        self.assertEqual(change[t.OFFSET].abs().sum(), 0)
        for v in t.targets([6] * 12, [0] * 12).values():
            self.assertEqual(v[:48].sum(), 96)
            self.assertFalse(v[48:].count_nonzero())
        self.assertRaises(ValueError, t.targets, [0] * 11, [0] * 12)
        self.assertRaises(ValueError, t.targets, [float("inf")] * 12, [0] * 12)

    def test_best_coordinate_matches_exhaustive_error_with_nonpositive_steps(self):
        x = torch.tensor([[3.0, 2.0, -1.0], [1.0, 4.0, 3.0]])
        levels = torch.tensor([[-4, 0, 3]], dtype=torch.int8)
        step = torch.tensor([[-0.3, 0.2, 0.25]])
        w = torch.tensor([[1.5, -0.75]])
        wanted = torch.tensor([[1.1, -1.2], [0.3, 0.1]])
        idx, sign, (prior, loss) = t.pursue(x, w, levels, step, wanted, 1)
        candidates = []
        for j in range(3):
            for move in (-1, 1):
                trial = levels.clone()
                trial[0, j] += move
                if not -4 <= trial[0, j] <= 3:
                    continue
                delta = (trial * step).bfloat16().float() - (
                    levels * step
                ).bfloat16().float()
                candidates.append(
                    (float((wanted - x @ delta.T @ w).square().sum()), j, move)
                )
        self.assertEqual((int(idx), int(sign)), min(candidates)[1:])
        self.assertAlmostEqual(loss, min(candidates)[0], places=5)
        self.assertLess(loss, prior)

    def test_distinct_independent_steps_with_saturation(self):
        rng = torch.Generator().manual_seed(22)
        levels = torch.randint(-4, 4, (12, 21), generator=rng, dtype=torch.int8)
        x, w, y, step = [
            torch.randn(shape, generator=rng)
            for shape in [(8, 21), (12, 7), (8, 7), (12, 21)]
        ]
        step[:, 0] = 0
        cols, signs, _ = t.pursue(x, w, levels, step, y)
        final = levels.scatter_add(1, cols, signs)
        self.assertTrue((final >= -4).all() and (final <= 3).all())
        self.assertTrue(((levels != final).sum(1) == 4).all())
        self.assertFalse((cols == 0).any())
        self.assertRaises(ValueError, t.pursue, x, w, levels, step * 0, y)

    def test_pipeline(self):
        jobs = list(campaign.plan())
        self.assertEqual(len(jobs), len({v.key for v in jobs}))
        self.assertLess(jobs.index(t.d.job()), jobs.index(t.job()))
        for task in capacity_live.PANELS:
            for j in capacity_live.jobs(task, t.m.RECORD):
                self.assertLess(jobs.index(t.job()), jobs.index(j))
                self.assertIn(t.DONE, j.requires)
        for k, replay in zip(t.m.RECORD, t.d.live.jobs(t.m.RECORD), strict=True):
            (direct,) = capacity_live.jobs("direct", [k])
            self.assertLess(jobs.index(direct), jobs.index(replay))
            self.assertIn(direct.marker, replay.requires)
