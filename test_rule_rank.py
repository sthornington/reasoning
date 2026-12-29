"""Regression coverage for the fixed-rank intervention and matched controls."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import campaign
import rule_rank as m
import rule_rank_report as report


class Rank(unittest.TestCase):
    def test_reporting_preserves_families_and_forms(self):
        rows = [(1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0)] * 24
        self.assertEqual(report.agreement(rows), ["0", "0", "0"])
        self.assertRaises(ValueError, report.grouped, rows[:-1])
        base = {"a": {"pairs": {1, 2}}, "b": {"pairs": {1}}}
        trial = {"a": {"pairs": {1}}, "b": {"pairs": {1, 2}}}
        self.assertEqual(report.score(trial, base, base, "pairs"), [3, 3, 2, 0, 1])

    def test_all_choices_and_paired_contrast(self):
        self.assertEqual(len(set(m.SUBSETS)), 70)
        gen = torch.Generator().manual_seed(4587)
        x = torch.randn(12, 8, dtype=torch.double, generator=gen)
        x[:, :4] *= 16
        x[2::4, :4] = -x[0::4, :4]
        x[3::4, :4] = -x[1::4, :4]
        scores = m.selections(x, [2, 1])
        self.assertEqual(scores[m.PAIRED]["indices"], [4, 5, 6, 7])
        self.assertEqual(scores[m.SINGLE]["indices"], [0, 1, 2, 3])
        for method, name in [(m.PAIRED, "family"), (m.SINGLE, "single")]:
            for values in scores.values():
                discarded = sorted(set(range(8)) - set(values["indices"]))
                errors = x[:, discarded].sum(1).view(3, 4)
                if method == m.PAIRED:
                    errors = errors.mean(1)
                expected = (errors[:2].square().mean() + errors[2].square().mean()) / 2
                self.assertAlmostEqual(values[name], float(expected), places=10)
        self.assertEqual(m.selections(x * 0, [2, 1])[m.PAIRED]["indices"], [0, 1, 2, 3])
        for a in (x.float() * float("nan"), x[:11], x[:, :7]):
            self.assertRaises(ValueError, m.selections, a, [2, 1])

    def test_gradient_per_example_replay_and_rollback(self):
        gen = torch.Generator().manual_seed(731)
        layer = torch.nn.Linear(9, 6, bias=False)
        x = torch.randn(3, 5, 9, generator=gen)
        body = SimpleNamespace(
            layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))]
        )
        pair = (torch.randn(8, 9, generator=gen), torch.randn(6, 8, generator=gen))
        before = layer(x)
        gain = torch.ones(1, 3, 8, requires_grad=True)
        with m.f.install(body, [0], [pair]):
            full = layer(x)
        with m.scales(body, [0], [pair], gain):
            actual = layer(x)
            self.assertTrue(torch.equal(full, actual))
            d = torch.autograd.grad(actual.square().sum(), gain)[0]
        self.assertTrue(torch.equal(layer(x), before))
        unit = 2**-10
        for side in (-1, 1):
            change = gain.detach().clone()
            change[0, 1, 3] += side * unit
            with m.scales(body, [0], [pair], change):
                answer = layer(x)
                self.assertTrue(torch.equal(full[[0, 2]], answer[[0, 2]]))
                here = answer[1].double().square().sum()
            if side < 0:
                low = here
        torch.testing.assert_close(
            (here - low) / (2 * unit), d[0, 1, 3].double(), rtol=0.002, atol=0.01
        )
        self.assertTrue(torch.equal(layer(x), before))
        self.assertEqual(m.restrict(pair, [0, 2, 3, 5])[0].shape, (4, 9))
        self.assertRaises(ValueError, m.restrict, pair, [0, 0, 1, 2])
        self.assertRaises(ValueError, m.restrict, pair, [0, 8, 9, 10])

    def test_training_derivative_matches_original(self):
        layer = torch.nn.Linear(11, 7, bias=False)
        body = SimpleNamespace(
            layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))]
        )
        engine = SimpleNamespace(model=SimpleNamespace(lm_head=torch.nn.Linear(7, 5)))
        x = torch.randn(3, 4, 11)
        pair = (torch.randn(8, 11), torch.randn(7, 8))
        labels = torch.tensor([[1, 3], [2, 4], [0, 1]])
        with (
            torch.no_grad(),
            patch.object(m.c, "SITES", [0]),
            patch.object(m.f.s.x, "forward", lambda body, inputs: layer(x)[:, -1]),
        ):
            g, ref = m.sensitivity(engine, body, [pair], (None, labels))
            self.assertEqual(g.shape, (1, 3, 8))
            self.assertEqual(ref.shape, (3,))
            self.assertGreater(float(g.norm()), 0)
            self.assertFalse(layer._forward_hooks)

    def test_frozen_roles(self):
        plan = list(campaign.plan())
        self.assertEqual(len({v.marker for v in plan}), len(plan))
        for student in m.STUDENTS.values():
            j = m.job(student)
            self.assertEqual(plan.count(j), 1)
            self.assertIn(student.done, j.requires)
            self.assertLess(plan.index(m.c.job(student)), plan.index(j))
            self.assertRaises(ValueError, m.path, student, m.LEADING)
            self.assertNotEqual(m.path(student, m.PAIRED), m.c.path(m.n.HALF, student))
        self.assertRaises(ValueError, list, m.batches(None, "eval"))
