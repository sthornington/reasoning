"""Protect falsifiable comparisons across intact, cut and repaired states."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

import refit_transfer as rt


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(self.mlp, name, nn.Linear(6, 6, bias=False))

    def forward(self, x):
        m = self.mlp
        return m.down_proj(m.gate_proj(x) * m.up_proj(x)) + x


class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Layer(), Layer()])

    def forward(self, input_ids, use_cache=False):
        x = input_ids
        for layer in self.layers:
            x = layer(x)
        return x


class Transfer(unittest.TestCase):
    @torch.no_grad()
    def test_repaired_path_and_exact_rollback(self):
        torch.manual_seed(73566)
        model = Stack()
        engine = SimpleNamespace(model=SimpleNamespace(model=model))
        keep = [torch.arange(4), torch.arange(4)]
        x = torch.randn(9, 6)
        pos = torch.arange(9)
        intact = model(x)
        pairs = rt.capture(engine, x, pos, keep)
        with rt.tr.sliced(model.layers, keep, {"hidden": 6, "width": 6, "keep": 4}):
            cut = model(x)
            self.assertFalse(torch.equal(cut, intact))
            with rt.repaired(engine, "refrozen", x, pos, pairs):
                result = [layer.mlp.down_proj.weight.clone() for layer in model.layers]
            self.assertTrue(torch.equal(cut, model(x)))
            with (
                self.assertRaisesRegex(RuntimeError, "test"),
                rt.repaired(engine, "reflow", x, pos, pairs),
            ):
                self.assertTrue(
                    torch.equal(result[0], model.layers[0].mlp.down_proj.weight)
                )
                self.assertFalse(
                    torch.equal(result[1], model.layers[1].mlp.down_proj.weight)
                )
                raise RuntimeError("test")
            self.assertTrue(torch.equal(cut, model(x)))
        self.assertTrue(torch.equal(intact, model(x)))

    def test_both_members_and_termination(self):
        cases = rt.panels()[0]
        rows = [[q.uid, q.answer, 1, True] for q in cases]
        record = {"seconds": 1.0, "rows": rows}
        rows[1][1:] = ["", rt.BUDGET, False]
        rows[3][1] = "?"
        wins, pairs = rt.outcome(record, cases)
        self.assertEqual(len(wins), 126)
        self.assertEqual(pairs, set(range(2, 64)))
        rows[1][1] = cases[1].answer
        self.assertRaises(ValueError, rt.outcome, record, cases)
        rows.pop(1)
        self.assertRaises(ValueError, rt.outcome, record, cases)

    def test_four_separate_trials(self):
        import campaign

        available = list(campaign.plan())
        for role in rt.LABELS:
            job = rt.job(role)
            self.assertIn(job, available)
            if role != "teacher":
                self.assertIn(rt.tr.marker(role), job.requires)
