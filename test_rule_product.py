"""Algebra, layout and deployment controls for physical products in a gated MLP."""

import unittest

import torch
import torch.nn.functional as F

import gate_trial
import rule_direct as d
import rule_product as g


class Product(unittest.TestCase):
    def test_exact_product_after_rescaling(self):
        rng = torch.Generator().manual_seed(41)
        x = torch.randn(31, 20, generator=rng)
        gate = torch.randn(20, generator=rng)
        up = torch.randn(6, 20, generator=rng)
        down = torch.randn(20, 6, generator=rng)
        reference = torch.randn(20, 12, generator=rng) * 2
        a, b, c = g.product(gate, up, down, reference)
        torch.testing.assert_close(c.square().mean(), reference.square().mean())
        result = (F.silu(x @ a.T) * (x @ b.T)) @ c.T
        target = ((x @ gate)[:, None] * (x @ up.T)) @ down.T
        torch.testing.assert_close(result, target, atol=5e-5, rtol=2e-5)

    def test_condition_changes_while_name_contrast_is_constant(self):
        request, evidence = g.targets(
            torch.tensor([0, 2, 1, 0]), torch.tensor([5.0, 5.0, 4.0, 4.0]), 3
        )
        self.assertEqual(request.tolist(), [[1, 0], [0, 1]] * 2)
        self.assertEqual(evidence[0].tolist(), [40, 0, -40])
        self.assertEqual(evidence[3].tolist(), [-32, 32, 0])
        self.assertTrue(torch.equal(evidence[::2], evidence[1::2]))
        self.assertRaises(ValueError, g.targets, torch.tensor([1, 1]), torch.ones(2), 3)
        rng = torch.Generator().manual_seed(5)
        head = torch.randn(3, 27, generator=rng)
        norm = torch.randn(27, generator=rng)
        cols = g.inverse(head, norm)
        torch.testing.assert_close((head * norm) @ cols, torch.eye(3))
        self.assertRaises(ValueError, g.inverse, torch.ones(3, 27), norm)

    def test_unique_quiet_block(self):
        activation = torch.tensor([[2, 2, 0, 1, 2, 0, 2, 0]], dtype=torch.float)
        winner, ids, share = g.choose(activation, torch.ones(6, 8), 4, 2)
        self.assertEqual((winner, ids, share), (1, [5, 7], 0.0))
        self.assertEqual(g.p.spans(1, list(range(257, 281))), slice(256, 512))
        self.assertRaises(ValueError, g.p.spans, 1, list(range(253, 277)))
        self.assertRaises(ValueError, g.p.spans, 0, [7] * 24)

    def test_independent_executable_files(self):
        jobs = {t.key: t for t in gate_trial.jobs()}
        for k in g.FILES:
            self.assertIn(k, g.t.FILES)
            self.assertNotIn(k, g.r.FILES)
            self.assertIn(g.DONE, d.job(k).requires)
            self.assertIn(g.DONE, g.r.trial(k).requires)
            self.assertIn(g.DONE, next(g.r.z.jobs([k])).requires)
            self.assertIn(g.DONE, next(gate_trial.t.jobs("direct", [k])).requires)
            self.assertIn(
                gate_trial.t.marker(k, "direct"),
                jobs["independent-direct-" + k].requires,
            )

    def test_counterfactual_signatures_are_orthogonal(self):
        from rule_product_report import statistics

        for index, (pattern, kind) in enumerate(
            [
                ([1, 1, 1, 1], "complete"),
                ([-1, 1, -1, 1], "shortcut"),
                ([1, 1, -1, -1], None),
                ([-1, 1, 1, -1], "constant"),
            ]
        ):
            result = statistics(pattern)
            self.assertEqual(result["share"], [float(i == index) for i in range(4)])
            for label in ("complete", "shortcut", "constant"):
                self.assertEqual(result[label], int(label == kind))
        self.assertRaises(ValueError, statistics, [1, 2, 3])
        self.assertRaises(ValueError, statistics, [0, 0, 0, float("nan")])
        self.assertEqual(statistics([0] * 4)["hits"], 0)
