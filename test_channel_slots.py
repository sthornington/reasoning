"""Tests for sorting retained channels without replacing the selected set."""

import unittest

import torch

import campaign
import capacity_live
import channel_slots as s
import code_fit as codec
import slot_report


class Slots(unittest.TestCase):
    def test_repetition_keeps_identity_sign_and_ties(self):
        a = [1, -1, 2, -4, 3, 0, 0]
        b = [2, -5, -3, 2, 0, 4, 0]
        self.assertEqual(slot_report.repeat_counts(a, b), [1, 1, 1, 1, 3])
        self.assertRaises(ValueError, slot_report.repeat_counts, a, b[:-1])
        self.assertEqual(slot_report.repeatability({24: {}}), [])
        self.assertRaises(
            ValueError,
            slot_report.repeatability,
            {24: {"energy": [1]}, 19: {"energy": [2]}},
        )

    def test_slot_identity_survives_unfilled_blocks(self):
        ids = torch.tensor([0, 1, 2, 4, 7, 9, 10, 11])
        energy = torch.tensor(
            [2.0, 2.0, 2.0, 9.0, 1.0, 3.0, 5.0, 1.0, 0.0, 3.0, 2.0, 1.0]
        )
        blocks, order, stay = s.layout(ids, energy, block=4)
        self.assertEqual(blocks.tolist(), [0, 2])
        self.assertEqual(order.tolist(), [0, 1, 2, 4, 7, 9, 10, 11])
        self.assertEqual(
            stay.tolist(), [True, True, True, False, False, True, True, True]
        )
        energy[7] = 99
        blocks, order, stay = s.layout(ids, energy, block=4)
        self.assertEqual(blocks.tolist(), [0, 1])
        self.assertTrue(torch.equal(order.sort().values, ids))
        self.assertEqual(order.tolist(), [0, 1, 2, 9, 4, 10, 11, 7])
        for seed in range(6):
            b, o, f = s.layout(ids, energy, seed, block=4)
            kept = (b[:, None] * 4 + torch.arange(4)).flatten()
            self.assertTrue(torch.equal(kept == o, f))
            self.assertTrue(torch.equal(o.sort().values, ids))
        self.assertRaises(ValueError, s.layout, ids.flip(0), energy, block=4)
        self.assertRaises(ValueError, s.layout, ids[:-1], energy, block=4)

    def test_each_group_chooses_lower_error_and_roundtrips(self):
        # With scale bits all zero, a base of -1/32 makes each step +1.
        raw = torch.zeros((3, 220), dtype=torch.uint8)
        raw.view(-1, 110)[:, 108:110] = torch.tensor(
            [-1 / 32], dtype=torch.float16
        ).view(torch.uint8)
        levels = torch.ones(3, 512, dtype=torch.int8)
        original = codec.repack(raw, levels)
        fresh = codec.repack(raw, torch.zeros_like(levels))
        target = levels.float()
        target[:, 256:] = 0
        fixed = torch.arange(512) < 256
        # Make the second candidate have a zero scale on block 2, so cannot encode +2.
        original.view(-1, 2, 110)[:, 1, 108:] = 0
        levels[:, 256:] = 2
        target[:, 256:] = 2
        levels[:, :256] = 0
        fresh = codec.repack(raw, levels)
        mixed, v = s.combine(original, fresh, target, torch.ones(512), fixed)
        self.assertEqual(v["anchored"], 3)
        self.assertEqual(v["total"], 6)
        self.assertEqual(v["error"], 0)
        self.assertGreater(v["fresh_error"], 0)
        self.assertTrue(torch.equal(mixed[:, :110], original[:, :110]))
        self.assertTrue(torch.equal(mixed[:, 110:], fresh[:, 110:]))
        self.assertTrue(torch.equal(s.decode(mixed), target))
        self.assertRaises(
            ValueError, s.combine, original, fresh, target, torch.ones(512), ~fixed
        )

    def test_local_comparison_pools_before_square_root(self):
        from slot_report import local_change

        candidate = [[1.0, 2.0, 9.0, 12.0]] * 26
        ref = [[4.0, 2.0, 4.0, 12.0]] * 26
        self.assertEqual(local_change(candidate, ref), [26, "+50.00%", 0, "-50.00%"])
        self.assertRaises(ValueError, local_change, candidate[1:], ref)

    def test_orthogonal_and_cancelling_errors(self):
        from slot_report import error_geometry

        self.assertEqual(
            error_geometry([[1, 3, 4, 6]]),
            ["75.00%", "25.00%", "+0.00%", "+0.00000", 0],
        )
        self.assertEqual(error_geometry([[1, 4, 1, 6]])[-2:], ["-1.00000", 1])
        self.assertRaises(ValueError, error_geometry, [[1, 1, 5, 8]])

    def test_queue_follows_locked_inputs(self):
        work = list(campaign.plan())
        self.assertEqual(len(s.m.SLOTS), 6)
        for n in s.SIZES:
            parent = s.job(n)
            self.assertEqual(work.count(parent), 1)
            self.assertIn((s.wide if n == 24 else s.j).DONE, parent.requires)
            for task in capacity_live.PANELS:
                for job in capacity_live.jobs(task, [s.key(n, k) for k in s.METHODS]):
                    self.assertIn(parent.marker, job.requires)
                    self.assertGreater(work.index(job), work.index(parent))
                    self.assertEqual(work.count(job), 1)
