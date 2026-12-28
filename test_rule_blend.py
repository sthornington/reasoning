"""Independent dense reference for regression with a low-rank constraint."""

import unittest

import torch

import campaign
import rule_blend as b
import rule_blend_report as report


class Blend(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(8613)

        def rand(*shape):
            return torch.randn(*shape, generator=generator, dtype=torch.double)

        self.x = rand(37, 23)
        self.z = torch.tensor([1] * 18 + [-1] * 19)
        self.w = rand(37).abs() + 0.1
        self.w /= self.w.sum()
        self.pairs = [(rand(7, 23), rand(17, 7)) for _ in range(2)]

    def test_dense_primal_reference(self):
        params = b.solve(self.x, self.w, self.z, self.pairs)
        x = self.x * self.w.sqrt()[:, None]
        l, r = [v @ u for u, v in self.pairs]
        middle = (l + r) / 2
        ridge = b.RIDGE * x.square().sum() / len(x)
        inputs = torch.cat([x, torch.eye(23) * ridge.sqrt()])
        q, upper = torch.linalg.qr(inputs)
        for k, (a, c) in params.items():
            y = x @ middle.T + b.SIGNS[k] * self.z[:, None] * (x @ ((l - r) / 2).T)
            targets = torch.cat([y, middle.T * ridge.sqrt()])
            u, s, vt = torch.linalg.svd(q.T @ targets, full_matrices=False)
            n = b.RANKS[k]
            best = torch.linalg.solve(upper, (u[:, :n] * s[:n]) @ vt[:n])
            self.assertEqual(a.size(0), n)
            self.assertEqual(a.dtype, torch.float16)
            self.assertLess(
                float((best.T - c.double() @ a.double()).norm() / best.norm()), 0.001
            )

    def test_donor_assignment_reversal(self):
        trial = b.solve(self.x, self.w, self.z, self.pairs)
        control = b.solve(self.x, self.w, -self.z, self.pairs)
        for k, key in ((b.FIT, b.SWAP), (b.AVG, b.AVG), (b.SMALL_AVG, b.SMALL_AVG)):
            for actual, expected in zip(trial[k], control[key], strict=True):
                self.assertTrue(torch.equal(actual, expected))

    def test_error_normalization_and_invalid_data(self):
        data = b.errors(
            self.x, self.pairs, dict(zip(["l", "r"], self.pairs, strict=True))
        )
        self.assertEqual(data["l"], 0)
        self.assertEqual(data["r"], data["distance"])
        with self.assertRaises(ValueError):
            b.solve(self.x * 0, self.w, self.z, self.pairs)
        with self.assertRaises(ValueError):
            b.solve(self.x, self.w, self.z * 0, self.pairs)

    def test_control_dependencies(self):
        tasks = list(campaign.plan())
        fit = b.job()
        self.assertIn(b.m.DONE, fit.requires)
        self.assertNotIn(b.r.marker("teacher"), fit.requires)
        for k in b.r.BLEND:
            self.assertEqual(b.f.marker(k), fit.marker)
            current = [t for t in tasks if t.key.endswith("-" + k)]
            self.assertEqual(len(current), 11)
            self.assertLess(tasks.index(fit), tasks.index(current[0]))
            self.assertIn(fit.marker, current[0].requires)

    def test_group_by_domain_and_normalize_across_layers(self):
        v = {
            "web": {"start": [True, False] * 24},
            "argument": {"space": [False, True] * 24, "start": [True, False] * 24},
            "rules": [1] * 4 + [-1] * 4,
        }
        v["rules"] *= 12
        self.assertEqual(report.metrics(v), [24, 0, 0, 24, 48, 0])
        layers = [
            {key: {"distance": d, b.FIT: 1} for key in ("tools", "rules")}
            for d in (2, 6)
        ]
        self.assertEqual(report.ratios(layers, b.FIT), [0.25, 0.25])
