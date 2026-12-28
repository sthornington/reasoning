"""Causal contrasts must cancel across positions and preserve the original pass."""

import unittest
from types import SimpleNamespace

import torch

import rule_trace as t
import rule_trace_report as report


class Trace(unittest.TestCase):
    def test_shared_input_geometry_respects_task_order(self):
        x = torch.zeros(16, 2)
        x[[0, 8], 0] = 1
        x[[4, 12], 1] = 2
        full = torch.eye(2)
        one, two = full[:1], full[1:]
        params = {
            t.split.PARENT: (full, full),
            t.split.KEEP: (one, one.T),
            t.split.REST: (two, two.T),
            t.split.SVD: (two, two.T),
        }
        scores = t.approximation(x, params)
        self.assertEqual(
            report.reconstruction(scores, "logic"), ["100.00%", "0.00%", "0.00%", 2, 0]
        )
        self.assertEqual(
            report.reconstruction(scores, "riddle"),
            ["0.00%", "100.00%", "100.00%", 0, 2],
        )

    def test_components_and_shape(self):
        x = torch.randn(8, 7, generator=torch.Generator().manual_seed(97))
        removed = [x - t.remove(x, k) for k in t.SIGNS]
        torch.testing.assert_close(sum(removed), x)
        for k, component in zip(t.SIGNS, removed, strict=True):
            torch.testing.assert_close(t.remove(component, k), torch.zeros_like(x))
        self.assertTrue(torch.equal(t.remove(x, "full"), x))
        self.assertFalse(t.remove(x, "decision").count_nonzero())
        self.assertRaises(ValueError, t.remove, x[:7], "constant")
        self.assertRaises(ValueError, t.remove, x, "other")

    def test_only_decision_is_replaced_and_hooks_are_removed(self):
        rng = torch.Generator().manual_seed(996)
        x = torch.randn(8, 5, 6, generator=rng)
        pos = (torch.arange(8), torch.tensor([3, 3, 3, 3, 4, 4, 4, 4]))
        proj = torch.nn.Linear(6, 6, bias=False).requires_grad_(False)
        body = SimpleNamespace(
            layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=proj))]
        )
        factors = [(torch.eye(6), torch.eye(6))]
        saved = {}
        base = proj(x)
        with t.replay(body, [0], factors, pos, saved, None):
            full = proj(x)
        self.assertTrue(torch.equal(full, base + 2 * x))
        self.assertTrue(torch.equal(proj(x), base))
        with t.replay(body, [0], factors, pos, saved, "full"):
            self.assertTrue(torch.equal(full, proj(x)))
        expected = full.clone()
        expected[pos] = base[pos]
        with t.replay(body, [0], factors, pos, saved, "decision"):
            self.assertTrue(torch.equal(expected, proj(x)))
        other = x.clone()
        other[pos] *= -1
        with t.replay(body, [0], factors, pos, saved, "interaction"):
            result = proj(other)
        torch.testing.assert_close(
            result[pos] - proj(other)[pos], t.remove(2 * x[pos], "interaction")
        )
        self.assertTrue(torch.equal(proj(x), base))

    def test_intervals_are_matched_by_task(self):
        scores = {
            k: ([v] * 4 + [-v] * 4) * 3
            for k, v in [("interaction", -1), ("rule", 2), ("clues", 3)]
        }
        self.assertEqual(report.contrast(scores, "logic", 100), (3, 3, 3))
        self.assertEqual(report.contrast(scores, "riddle", 100), (-4, -4, -4))
        self.assertEqual(report.results([1, 1, 1, -1], [-1, -1, 1, 1])[2:5], (2, 1, 2))
