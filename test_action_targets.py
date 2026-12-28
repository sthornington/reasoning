"""Tests for evidence-conditioned and pooled first-token supervision."""

import unittest
from unittest.mock import patch

import torch

import action_targets as a
import block_trade as z


class Evidence(unittest.TestCase):
    def setUp(self):
        self.labels = [0, 1] * 6 + [2] * 12 + [3] * 12

    def test_matched_and_pooled(self):
        dist = torch.full((100, 5), 0.2)
        other = dist.clone()
        a.assign(dist, self.labels, False)
        a.assign(other, self.labels, True)
        self.assertEqual(dist[64:].argmax(1).tolist(), self.labels)
        self.assertTrue(torch.equal(dist[:64], other[:64]))
        self.assertTrue(torch.all(other[:64] == 0.2))
        torch.testing.assert_close(other.sum(1), torch.ones(100))
        m, p = (t[64:].reshape(3, 12, 5) for t in (dist, other))
        torch.testing.assert_close(m.sum(0), p.sum(0))
        self.assertTrue(torch.equal(p[0], p[1]) and torch.equal(p[0], p[2]))
        self.assertFalse(torch.equal(p[0, 0], p[0, 1]))
        with self.assertRaises(ValueError):
            a.assign(other, [1] * 36, True)

    def test_order_and_exact_triples(self):
        def fake(engine, batch):
            return torch.nn.functional.one_hot(torch.tensor(batch), 5).float()

        decisions = [0] * 64 + self.labels
        decisions[67] = decisions[79] = decisions[93] = 4
        order = list(reversed(range(100)))
        batches = []
        for i in range(0, 100, 8):
            loc = order[i : i + 8]
            batches.append(([decisions[j] for j in loc], loc, None))
        with patch.object(z.w, "logits", fake):
            rec = a.evaluate(None, batches, self.labels)
            self.assertEqual(a.summary(rec)[1:], [11, 11, 11, 10])
            self.assertRaises(ValueError, a.evaluate, None, batches[1:], self.labels)
            self.assertRaises(ValueError, a.evaluate, None, batches * 2, self.labels)
        self.assertRaises(ValueError, a.summary, rec[:-1])
        self.assertRaises(ValueError, a.summary, [[float("nan"), True]] * 36)

    def test_identifiers(self):
        self.assertFalse(set(z.TEACHERS) & set(a.GUIDES))
        for guide in z.GUIDES:
            for model in z.keys(24, guide):
                n, kind = z.t.role(model)
                self.assertEqual(n, 24)
                self.assertEqual(z.teacher_for(kind), guide)
                self.assertEqual(z.t.receipt(model), z.marker(n, guide))
