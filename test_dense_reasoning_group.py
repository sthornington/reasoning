import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import dense_reasoning_drift as drift
import dense_reasoning_group as g
import dense_reasoning_group_report as report


class Grouped(unittest.TestCase):
    def test_invert_and_chunk(self):
        w = torch.randn(519, 192, dtype=torch.bfloat16)
        old = w.clone()
        for ids in (torch.arange(w.size(1)), torch.randperm(w.size(1))):
            file = io.BytesIO()
            g.down_matrix(file, w, ids)
            self.assertTrue(torch.equal(w, old))
            self.assertEqual(
                file.tell(), 2 * w.shape[1] + w.numel() // 2 + 2 * w.numel() // 64
            )
            file.seek(0)
            y = torch.zeros_like(w)
            g.down_matrix(file, y)
            self.assertTrue(torch.equal(y[:, ids], drift.rounded(w[:, ids], 4)))
            self.assertFalse(file.read())
        with self.assertRaises(ValueError):
            g.down_matrix(io.BytesIO(), w, torch.zeros(w.size(1), dtype=torch.long))
        with self.assertRaises(ValueError):
            g.down_matrix(io.BytesIO(bytes(384)), w)

    def test_sort_and_order_effect(self):
        w = torch.ones(128, 128, dtype=torch.bfloat16)
        w[:, 1::2] = 64
        layer = SimpleNamespace(
            mlp=SimpleNamespace(down_proj=SimpleNamespace(weight=w))
        )
        body = SimpleNamespace(layers=[layer])
        scores = torch.rand(2, 1, 128)
        with patch.object(g.r, "WIDTH", 128), patch.object(g.r, "DEPTH", 1):
            for name in g.ARMS:
                order = g.orders(body, scores, name)
                self.assertEqual(order.shape, (1, 128))
                self.assertTrue(torch.equal(order[0].sort().values, torch.arange(128)))
                if name == g.RMS:
                    self.assertTrue(torch.equal(order[0, :64], torch.arange(1, 128, 2)))
                    self.assertTrue(
                        torch.equal(drift.rounded(w[:, order[0]], 4), w[:, order[0]])
                    )
                if name == g.PLAIN:
                    self.assertFalse(torch.equal(drift.rounded(w, 4), w))
                if name == g.ACTIVE:
                    self.assertTrue(
                        torch.equal(
                            order, scores[1].argsort(descending=True, stable=True)
                        )
                    )
                if name == g.EFFECT:
                    self.assertTrue(
                        torch.equal(
                            order, scores[0].argsort(descending=True, stable=True)
                        )
                    )

    def test_jobs(self):
        trials = list(g.jobs())
        self.assertEqual(len({job.key for job in trials}), 10)
        self.assertEqual(list(report.milestones()), [job.marker for job in trials])
        for initial, repeat in zip(trials[:5], trials[5:], strict=True):
            self.assertIn(initial.marker, repeat.requires)
            self.assertIn(g.p.DONE, initial.requires)
