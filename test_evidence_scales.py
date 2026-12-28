"""Check the exact conditional, sign and common-shift controls."""

import unittest
from unittest.mock import patch

import torch

import evidence_scales as e


class ScaleResponse(unittest.TestCase):
    def test_assignment_and_clipping(self):
        q = e.targets(128, "cpu")
        self.assertTrue(torch.equal(q[:, 0], -q[:, 1]))
        self.assertTrue(torch.equal(q[:48, 0].reshape(-1, 4).sum(1), torch.zeros(12)))
        self.assertEqual(int(q[:, 2].sum()), -24)
        self.assertEqual(int(q[48:].abs().sum()), 0)
        self.assertRaises(ValueError, e.targets, 47, "cpu")
        dx, pred = e.solve(torch.eye(128))
        torch.testing.assert_close(dx, q * e.pg.BOUND)
        torch.testing.assert_close(dx, pred)
        self.assertRaises(ValueError, e.solve, torch.zeros(48, 10))
        self.assertRaises(ValueError, e.solve, torch.full((128, 128), float("nan")))

    def test_sensitivity_against_direct_differentiation(self):
        from types import SimpleNamespace

        rng = torch.Generator().manual_seed(71)
        proj = torch.nn.Linear(512, 5, bias=False)
        proj.requires_grad_(False)
        fake = [SimpleNamespace(mlp=SimpleNamespace(down_proj=proj))] * 26
        inputs = torch.randn((4, 3, 512), generator=rng)
        loc = (torch.arange(4), torch.tensor([1, 0, 2, 2]))
        base = proj(inputs)

        def predict(_, batch):
            return proj(inputs)[loc]

        def gap(pred):
            return pred[:, 0] - pred[:, 1:].logsumexp(1)

        with (
            patch.object(e.t.core, "layers_of", return_value=fake),
            patch.object(e.writer, "logits", predict),
            patch.object(e, "margin", gap),
            torch.no_grad(),
        ):
            actual = e.sensitivity(None, (inputs, loc), False)
        self.assertFalse(proj._forward_hooks)
        self.assertTrue(torch.equal(proj(inputs), base))
        scale = torch.ones(5, 2, requires_grad=True)

        def forward(z):
            return gap(
                torch.nn.functional.linear(
                    inputs[loc], proj.weight * z.repeat_interleave(256, 1)
                )
            )

        reference = torch.autograd.functional.jacobian(forward, scale)
        torch.testing.assert_close(
            actual, reference.flatten(1), atol=0.00001, rtol=0.00001
        )

    def test_matched_counts(self):
        rows = [[1.0, True], [-0.5, False]] * 24
        self.assertEqual(e.summary(rows), (1, -0.5, 1.5, 24, 0, 24))
        self.assertRaises(ValueError, e.summary, rows[1:])
        self.assertEqual(e.summary([[1, True]] * 48)[-1], 0)

    def test_jobs(self):
        import campaign

        jobs = list(campaign.plan())
        place = {v.key: i for i, v in enumerate(jobs)}
        self.assertEqual(len(jobs), len(place))
        for g in e.ARMS:
            job = e.job(g)
            self.assertIn(e.r.marker(g), job.requires)
            for k in e.keys(g):
                self.assertEqual(e.t.receipt(k), job.marker)
                self.assertEqual(e.teacher_for(e.t.role(k)[1]), g)
                for prefix in ("state-tool-direct-", "layer-reserve-"):
                    i = place[prefix + k]
                    self.assertLess(place[job.key], i)
                    self.assertIn(job.marker, jobs[i].requires)

    def test_forecast(self):
        import evidence_scale_report as report

        for col, expected in zip(e.targets(128, "cpu").T, [2, -2, 0], strict=True):
            self.assertEqual(report.forecast({"forecast": col.tolist()}), [expected, 0])
