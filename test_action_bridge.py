"""Causal adapter mapping, template controls and work replay invariants."""

import unittest
from types import SimpleNamespace

import torch

import action_bridge as a
import gate_boundary as b
import gate_prefix as p


class Replay(unittest.TestCase):
    def test_stopping_and_matched_suffixes(self):
        self.assertEqual(b.split([18, 35, 23, 2]), ([18], "closed"))
        self.assertEqual(b.split([2]), ([], "early"))
        self.assertEqual(b.split([9] * b.policy.CAP)[1], "limit")
        for t in ([], [1], [2, 2], [8] * (b.policy.CAP + 1)):
            self.assertRaises(ValueError, b.split, t)
        original = list(range(10, 34))
        self.assertEqual(p.variant(original, "first4")[:-3], original[:4])
        self.assertEqual(p.variant(original, "last4")[:-3], original[-4:])
        self.assertEqual(p.variant(original, "reverse")[:-3], original[::-1])
        self.assertEqual(p.variant(original, "full"), p.variant(original, "repeat"))
        self.assertEqual(p.variant(original, "full")[:-2], p.variant(original, "bare"))
        self.assertEqual(p.variant(original, "empty"), [35, 6566, 1058])
        self.assertRaises(ValueError, p.variant, original, "unknown")

    def test_charge_discarded_and_inserted_tokens(self):
        class Engine:
            def __init__(self, tokens):
                self.tokens = tokens

            def complete(self, ids, limit):
                self.ids = ids
                return [{"tokens": self.tokens} for _ in ids]

            def decode(self, reply, limit):
                return "done", len(self.tokens) - 1, True

        reader = b.Reader.__new__(b.Reader)
        reader.generate_work = reader.label = True
        reader.actions, reader.first = [], []
        reader.states = b.Counter()
        reader.long = Engine([99, 35, 19, 2])
        reader.direct = Engine([18, 2])
        self.assertEqual(reader.batch([[34]]), [("done", 9, True)])
        self.assertEqual(reader.direct.ids, [[34, 99, *b.policy.END]])
        self.assertEqual(reader.states, {"closed": 1})


class Mapping(unittest.TestCase):
    def test_center_and_guard(self):
        gen = torch.Generator().manual_seed(7717)
        x, y = torch.randn(2, 12, 128, generator=gen)
        matrix = torch.randn(8, 128, generator=gen)
        target = a.center((y - x) @ matrix.T)
        z = a.correction(x, y, matrix)
        self.assertEqual(z.shape, matrix.shape)
        self.assertLess(float((x @ z.T - target).norm()), 0.08 * float(target.norm()))
        self.assertLess(float((y @ z.T).norm()), 0.08 * float(target.norm()))
        self.assertLess(float(a.center(torch.ones_like(x)).abs().max()), 1e-6)
        self.assertRaises(ValueError, a.center, x[:4])
        self.assertTrue(
            torch.equal(a.correction(x, x, matrix), torch.zeros_like(matrix))
        )

    def test_hook_on_last_position_and_rollback(self):
        model = torch.nn.Identity()
        layer = SimpleNamespace(mlp=SimpleNamespace(down_proj=model))
        x = torch.zeros((3, 4, 2))
        ends = torch.tensor([0, 2, 3])
        y = torch.tensor([[1.0, 0.0], [2.0, 1.0], [3.0, 2.0]])
        f = torch.eye(2)
        with a.inject([layer], ends, {0: y * 0}, {0: y}, [(f, f)], [0]):
            result = model(x)
            self.assertTrue(
                torch.equal(
                    result[torch.arange(3), ends], a.center(y) * (a.d.ALPHA / a.d.RANK)
                )
            )
            self.assertEqual(int(result.count_nonzero()), 4)
        self.assertFalse(model._forward_hooks)
        self.assertTrue(torch.equal(model(x), x))

    def test_selection_and_weakest_action(self):
        groups = a.select(list(range(26)))
        self.assertEqual(groups["best"], [22, 23, 24, 25])
        self.assertFalse(set(groups["best"]) & set(groups["random"]))
        tokens = {k: {i} for i, k in enumerate(a.LABELS)}
        labels = ["FACT", "WEB", "NO"] * 12
        logits = torch.zeros((36, 5))
        for i, label in enumerate(labels):
            logits[i, next(iter(tokens[label]))] = 3
        logits[0, 1] = 5
        logits[5, 4] = 6
        s = a.score(logits, labels, tokens)
        self.assertEqual(s["weakest"], [-2.0] + [3.0] * 11)
        self.assertEqual(s["counts"], [11, 12, 11])
        self.assertEqual(s["all"], 10)
