"""Serial tasks, shared parameter identity, per-visit cache slots and exact restoration."""

import re
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from loop_report import responses
from loop_tasks import DESIGN, puzzles
from loop_trial import layout, lesson, schedule
from transfer import low_rank


class Block(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(1, 1)
        self.self_attn.layer_idx = index

    def forward(self, x):
        return x + 4


def fixture():
    body = nn.Module()
    body.layers = nn.ModuleList([Block(i) for i in range(26)])
    body.config = SimpleNamespace(num_hidden_layers=26)
    return SimpleNamespace(model=SimpleNamespace(model=body, config=body.config))


class LoopTests(unittest.TestCase):
    def test_shared_layers(self):
        engine = fixture()
        body = engine.model.model
        original = body.layers
        before = list(body.parameters())
        x = torch.tensor(1.0)
        for mode, total, effect in [
            ("repeat", 32, 1),
            ("full", 32, 4),
            ("plain", 26, 4),
            ("boost", 26, 5),
        ]:
            with layout(engine, 10, mode) as physical:
                self.assertIs(physical, original)
                self.assertEqual(list(body.parameters()), before)
                self.assertEqual(body.config.num_hidden_layers, total)
                self.assertEqual(
                    [b.self_attn.layer_idx for b in body.layers], list(range(total))
                )
                self.assertEqual(
                    [b.self_attn.layer_idx for b in original], list(range(26))
                )
                idx = 16 if total == 32 else 10
                self.assertIs(
                    body.layers[idx].self_attn.q_proj, original[10].self_attn.q_proj
                )
                self.assertEqual(body.layers[idx](x).item(), 1 + effect)
                self.assertEqual(original[10](x).item(), 5)
            self.assertIs(body.layers, original)
            self.assertEqual(body.config.num_hidden_layers, 26)

    def test_shared_adapter_gradients_and_merge(self):
        engine = fixture()
        body = engine.model.model
        body.requires_grad_(False)
        x = torch.tensor([[1.0]])
        with layout(engine, 4, "repeat") as physical:
            proj = physical[4].self_attn.q_proj
            repeat = body.layers[10].self_attn.q_proj
            raw = proj(x).detach()
            (a, b), merge = low_rank(proj, 1)
            with torch.no_grad():
                a.fill_(1.0)
                b.fill_(0.25)
            (proj(x) + repeat(x)).sum().backward()
            self.assertEqual(b.grad.item(), 4.0)
        merge()
        self.assertTrue(torch.allclose(proj(x), raw + 0.5))

    def test_rollback(self):
        engine = fixture()
        old = engine.model.model.layers
        with self.assertRaises(ZeroDivisionError), layout(engine, 4, "repeat"):
            raise ZeroDivisionError()
        self.assertIs(old, engine.model.model.layers)
        with self.assertRaises(ValueError):
            schedule(26, 21, "repeat")

    def test_pair_diagnosis(self):
        rows = puzzles("fresh")[:8]
        a, b, c, d, e, *_ = rows
        guesses = [a.answer, b.answer, d.answer, c.answer, e.answer, e.answer, "", "Q"]
        r = {
            "rows": [
                {"uid": q.uid, "pred": ans}
                for q, ans in zip(rows, guesses, strict=True)
            ]
        }
        self.assertEqual(responses(rows, r), [1, 1, 1, 1, 2])

    def test_pairs(self):
        maps = set()
        for split, (_, count, hops) in DESIGN.items():
            rows = puzzles(split)
            self.assertEqual(len(rows), 2 * count * len(hops))
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(
                    sum(x != y for x, y in zip(a.prompt, b.prompt, strict=True)), 1
                )
                self.assertNotEqual(a.answer, b.answer)
                edges = dict(re.findall("([A-P])->([A-P])", a.prompt))
                self.assertEqual(len(edges), 16)
                key = tuple(sorted(edges.items()))
                self.assertNotIn(key, maps)
                maps.add(key)
                for r in (a, b):
                    pos = re.search(r"(?:from|Start at) ([A-P])", r.prompt)[1]
                    for i in range(int(r.domain[3:])):
                        pos = edges[pos]
                    self.assertEqual(pos, r.answer)
                    self.assertIn(
                        r.answer, re.search("([A-P]) or ([A-P])", r.prompt).groups()
                    )
        self.assertEqual(len(lesson()), 1920)
