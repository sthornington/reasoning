"""Probe pair invariance, numerical recovery and intervention rollback."""

import re
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from subtraction import COUNTS, choose, coefficient, contrast, inputs, tasks
from subtraction_check import candidates, job, matches
from subtraction_probe import movement, restore_at
from subtraction_report import rescue_counts
from subtraction_swap import exchange


class SubtractionTests(unittest.TestCase):
    def test_exchange_undo(self):
        a, b = ([SimpleNamespace(mlp=object()) for _ in range(3)] for _ in range(2))
        left, right = ([x.mlp for x in group] for group in (a, b))
        with self.assertRaises(RuntimeError), exchange(a, b, [0, 2]):
            self.assertEqual([x.mlp for x in a], [right[0], left[1], right[2]])
            self.assertEqual([x.mlp for x in b], [left[0], right[1], left[2]])
            raise RuntimeError("Interruption")
        self.assertEqual([x.mlp for x in a], left)
        self.assertEqual([x.mlp for x in b], right)

    def test_rescue_ignores_unrelated_gains(self):
        self.assertEqual(
            rescue_counts({0, 1, 2, 3}, {0, 1, 4}, {0, 3, 4, 5}), (1, 2, 1, 2)
        )

    def test_permanent_probe(self):
        self.assertTrue(matches({"net": 1.0}, {"net": 1.000001}))
        self.assertFalse(matches({"net": 1.0}, {"net": 1.001}))
        self.assertFalse(matches({"net": 1.0}, {"net": 1.0, "control": 0}))
        for seed in (1917, 7093):
            required = job(seed).requires
            self.assertEqual({p.parent.name for p in required}, set(candidates(seed)))
            self.assertEqual(len(required), 11)

    def test_disjoint_questions(self):
        seen = set()
        for split, count in COUNTS.items():
            rows = tasks(split)
            self.assertEqual(len(rows), count * 4)
            for i, (total, a, b, diff) in enumerate(inputs()[split]):
                group = rows[4 * i : 4 * (i + 1)]
                self.assertEqual(
                    [int(r.answer) for r in group],
                    [total - a - b, total - a - b - diff, total - a, total - a],
                )
                for r in group[:2]:
                    x, y, z = map(int, re.findall(r"[0-9]+", r.prompt))
                    self.assertEqual(x - y - z, int(r.answer))
                    key = (x, min(y, z), max(y, z))
                    self.assertNotIn(key, seen)
                    seen.add(key)
                if split != "unit":
                    for left, right in [group[:2], group[2:]]:
                        self.assertEqual(
                            sum(
                                x != y
                                for x, y in zip(left.prompt, right.prompt, strict=True)
                            ),
                            1,
                        )

    def test_control_cancels_shift(self):
        values = torch.tensor([[1.0, 0.0], [2.0, 1.0], [9.0, 0.0], [10.0, 0.0]])
        self.assertTrue(torch.equal(contrast(values), torch.tensor([[0.0, -1.0]])))
        old = torch.zeros(4, 2)
        self.assertEqual(movement(old, old + 3)["net"], 0)
        self.assertEqual(choose(list(range(26)))["top"], [25, 24, 23, 22, 21, 20])

    def test_dual_ridge(self):
        torch.manual_seed(19328)
        features = torch.randn(8, 13, dtype=torch.float64)
        missing = torch.randn(8, 7, dtype=torch.float64)
        decay = 0.1 * (features @ features.T).diagonal().mean()
        expected = torch.linalg.solve(
            features.T @ features + torch.eye(13, dtype=torch.float64) * decay,
            features.T @ missing,
        )
        actual = coefficient(features, missing)
        torch.testing.assert_close(actual, expected.T.float(), atol=1e-6, rtol=1e-5)
        self.assertEqual(coefficient(features * 0, missing).abs().sum().item(), 0)

    def test_output_replacement_rollback(self):
        def blocks(weight):
            mlp = nn.Linear(2, 2, bias=False)
            nn.init.constant_(mlp.weight, weight)
            return [SimpleNamespace(mlp=mlp)]

        source, target = blocks(2), blocks(1)
        vector = torch.ones((2,))
        baseline = target[0].mlp(vector)
        with self.assertRaises(RuntimeError), restore_at(target, source, [0]):
            torch.testing.assert_close(target[0].mlp(vector), source[0].mlp(vector))
            raise RuntimeError("Rollback")
        torch.testing.assert_close(target[0].mlp(vector), baseline)
