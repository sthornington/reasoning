import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import channel_replay as cr


class ChannelReplay(unittest.TestCase):
    def test_membership_is_independent_of_position(self):
        order = torch.tensor([[1, 2, 0, 3], [0, 1, 2, 3]])
        reverse = torch.tensor([[2, 1, 3, 0], [1, 0, 2, 3]])
        counts = cr.compare(order, reverse, 2)
        self.assertEqual(counts, {"total": 4, "lost": 0, "changed": 6, "distance": 1})
        swapped = order.clone()
        swapped[1] = torch.tensor([3, 1, 2, 0])
        self.assertEqual(
            cr.compare(order, swapped, 2),
            {"total": 4, "lost": 1, "changed": 2, "distance": 3},
        )
        self.assertRaises(ValueError, cr.compare, order, torch.zeros_like(order), 2)
        self.assertRaises(ValueError, cr.compare, order, order, 4)

    def test_capture_exact_matrices(self):
        ids = torch.tensor([[2, 1, 0], [1, 0, 2]])
        values = [torch.randn(4, 2).bfloat16() for _ in range(2)]
        with (
            TemporaryDirectory() as tmp,
            patch.object(cr, "ROOT", Path(tmp)),
            patch.object(cr.b.f, "N", 2),
            patch.object(cr.b.f, "HIDDEN", 4),
            patch.object(cr.b, "WIDTH", 3),
            patch.object(cr.s, "WIDTH", 2),
        ):
            sha = cr.persist("reply", ids, [(None, None, t) for t in values])
            record = {"sha256": sha, "trial": {"order": cr.digest(ids.tolist())}}
            saved, mats = cr.frozen("reply", record, "cpu")
            self.assertTrue(torch.equal(ids, saved))
            self.assertTrue(
                all(torch.equal(a, b) for a, b in zip(values, mats, strict=True))
            )
            record["trial"]["order"] = "changed"
            self.assertRaises(ValueError, cr.frozen, "reply", record, "cpu")
            record["sha256"] = "changed"
            self.assertRaises(ValueError, cr.frozen, "reply", record, "cpu")

    def test_replication_first(self):
        import channel_deploy as d

        self.assertIn(cr.DONE, next(d.jobs()).requires)
        self.assertIn(cr.r.DONE, cr.job().requires)
