"""Verify scale independence of the auxiliary loss, fresh pairs and exported checks."""

import unittest

import torch

import writer_angle as a


class Direction(unittest.TestCase):
    def test_derivative(self):
        x = torch.tensor([0.4, -0.2, 0.6], dtype=torch.double, requires_grad=True)
        y = torch.tensor([-0.2, 0.3, 0.4], dtype=torch.double)
        pos = a.direction(x, y, 1)
        neg = a.direction(x, y, -1)
        self.assertAlmostEqual(float((pos + neg).detach()), 4)
        self.assertAlmostEqual(
            float(pos.detach()), float(a.direction(x.detach() * 0.1, y * 3, 1))
        )
        pos.backward()
        self.assertGreater(float(x.grad.norm()), 0)
        self.assertAlmostEqual(float(x.detach() @ x.grad), 0)
        with self.assertRaises(ValueError):
            a.direction(x, y, 0)

    def test_softmax(self):
        logits = torch.tensor([[3.0, -800], [-800.0, 3.0]], requires_grad=True)
        p = logits[:1].detach().softmax(-1)
        obj = a.loss(logits, p, p.flip(1), 1)
        self.assertLess(float(obj.detach()), 1e-6)
        self.assertAlmostEqual(
            float(a.loss(logits, p, p.flip(1), -1).detach()), 0.4, places=5
        )
        obj.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        first = [[1] * 64, [1] * 64, [1] * 64]
        self.assertEqual(a.compare(first, first, draws=80)[0], "+0.00000")

    def test_fresh(self):
        self.assertEqual(len(a.fresh()), 128)
        self.assertFalse(set(a.fresh()) & set(a.e.fresh()))

    def test_campaign(self):
        import campaign
        import gate_trial as gate
        import work_repeat as r

        plan = list(campaign.plan())
        pos = {w.marker: i for i, w in enumerate(plan)}
        self.assertEqual(len(plan), len(pos))
        for n in a.t.WIDTHS:
            for job in a.jobs(n):
                self.assertEqual(plan[pos[job.marker]], job)
                for req in job.requires:
                    self.assertLess(pos[req], pos[job.marker])
            for teacher in a.LABELS:
                for k in a.keys(n, teacher):
                    self.assertEqual(a.t.receipt(k), a.marker(n, teacher))
                    self.assertLess(pos[a.marker(n, "both")], pos[r.z.marker(k)])
                    self.assertLess(pos[r.z.marker(k)], pos[r.marker(k)])
                    for mode in ("direct", "deliberating"):
                        self.assertLess(pos[a.t.receipt(k)], pos[gate.marker(k, mode)])
