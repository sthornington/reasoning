"""Check activation interventions, ridge transport, precision budgets and rollback."""

import unittest
from types import SimpleNamespace

import torch

import closing_edit as c
import precision_patch as p
import precision_trial as trial


class ClosingEdit(unittest.TestCase):
    def test_distinct_questions_and_selection(self):
        from reasoning_guard import questions

        discovery, hold = (list(c.cases(s)) for s in c.SPLITS)
        self.assertEqual(len(set(discovery + hold)), 56)
        self.assertFalse(
            {q for q, _ in discovery + hold} & {r.prompt for r in questions()}
        )
        values = {str(i): [[float(i), -float(i)]] for i in range(26)}
        sites = c.selection(values, [[0, 0]])
        self.assertEqual(sites["high"], [0, 1, 2, 3])
        self.assertEqual(sites["low"], [22, 23, 24, 25])
        self.assertEqual(sites["high"], sites["shuffle"])
        self.assertEqual(len({i for v in sites.values() for i in v}), 12)
        self.assertEqual(sites, c.selection(values, [[0, 0]]))
        with self.assertRaises(ValueError):
            c.distance([[0, float("nan")]], [[1, 2]])
        with self.assertRaises(ValueError):
            c.distance([[0, 0]], [[1, 2], [2, 3]])
        del values["17"]
        with self.assertRaises(ValueError):
            c.selection(values, [[0, 0]])

    def test_dual_matches_primal(self):
        gen = torch.Generator().manual_seed(77)
        x, y = (torch.randn(48, n, generator=gen, dtype=torch.double) for n in (17, 7))
        lam = c.PENALTY * x.square().sum(1).mean()
        expected = torch.linalg.solve(
            x.T @ x + torch.eye(17, dtype=x.dtype) * lam, x.T @ y
        ).T
        torch.testing.assert_close(c.correction(x, y), expected)
        shuffled = c.shuffled_indices(48)
        self.assertEqual(sorted(shuffled), list(range(48)))
        self.assertTrue(all(i != k and i % 2 == k % 2 for i, k in enumerate(shuffled)))
        self.assertTrue(
            all(a + 1 == b for a, b in zip(shuffled[::2], shuffled[1::2], strict=True))
        )
        torch.testing.assert_close(
            c.correction(x, y, True), c.correction(x, y[shuffled])
        )
        with self.assertRaises(ValueError):
            c.correction(x * 0, y)

    def test_real_hooks_and_rollback(self):
        class Net(torch.nn.Module):
            def __init__(self, width):
                super().__init__()
                self.layers = torch.nn.ModuleList([torch.nn.Module()])
                layer = self.layers[0]
                layer.mlp = torch.nn.Sequential()
                layer.mlp.add_module("up", torch.nn.Linear(8, width, bias=False))
                layer.mlp.add_module("down_proj", torch.nn.Linear(width, 8, bias=False))

            def forward(self, input_ids, use_cache):
                x = torch.nn.functional.one_hot(input_ids, 8).float()
                return SimpleNamespace(last_hidden_state=self.layers[0].mlp(x))

        def make(width):
            return SimpleNamespace(
                model=SimpleNamespace(
                    model=Net(width), lm_head=torch.nn.Linear(8, 40, bias=False)
                )
            )

        a, b = make(12), make(19)
        rows = [[i % 8, 1, (i + 3) % 8] if i % 2 else [i % 8] for i in range(48)]
        batches = list(c.data(rows, 0, "cpu"))
        before = c.margins(a, batches)
        block = c.mlps(a)[0]
        w = block.down_proj.weight
        original = w.detach().clone()
        saved = c.features(a, b, batches, [0])
        x, y = saved[0]
        self.assertEqual(x.shape, (48, 12))
        final = torch.nn.functional.one_hot(
            torch.tensor([r[-1] for r in rows]), 8
        ).float()
        torch.testing.assert_close(x, block.up(final))
        torch.testing.assert_close(y, c.mlps(b)[0](final) - block(final))
        with self.assertRaisesRegex(ValueError, "rollback"), c.edit(a, saved, [0], False):
            self.assertFalse(torch.equal(original, block.down_proj.weight))
            raise ValueError("rollback")
        self.assertIs(block.down_proj.weight, w)
        self.assertTrue(torch.equal(original, w))
        with c.swap(a, b, [0]):
            torch.testing.assert_close(block(final), c.mlps(b)[0](final))
        self.assertEqual(c.margins(a, batches), before)
        self.assertFalse(block._forward_hooks or block.down_proj._forward_hooks)

    def test_unknown_arms_rejected(self):
        with self.assertRaises(ValueError):
            c.name("new")
        with self.assertRaises(ValueError):
            trial.tag("new")
        with self.assertRaises(ValueError):
            p.file("new")

    def test_gguf_storage_and_boundaries(self):
        q = set(p.selected("query"))
        v = set(p.selected("value"))
        self.assertEqual((len(q), len(v), len(q | v)), (6, 6, 12))
        self.assertEqual(q | v, set(p.selected("early")))
        self.assertFalse((q | v) & set(p.selected("late")))
        self.assertEqual(p.dimensions(SimpleNamespace(shape=[5, 4])), (5, 4, 1, 1))
        self.assertNotEqual(p.dimensions(SimpleNamespace(shape=[4, 5])), (5, 4, 1, 1))
        with self.assertRaises(ValueError):
            p.dimensions(SimpleNamespace(shape=[4, 0]))
        self.assertEqual(
            {j.key for j in trial.jobs()}, {"precision-" + k for k in p.ARMS}
        )
        tasks = {j.key: j for j in c.jobs()}
        for a in c.ARMS:
            for prefix in ("mcp-", "reasoning-guard-"):
                self.assertIn(c.done(a), tasks[prefix + c.name(a)].requires)
