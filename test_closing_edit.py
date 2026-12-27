"""Check activation interventions, ridge transport, precision budgets and rollback."""

import unittest
from types import SimpleNamespace

import torch

import closing_edit as c
import closing_positions as positions
import context_fit
import precision_patch as p
import precision_trial as trial


class ClosingEdit(unittest.TestCase):
    def test_primal_and_dual_use_same_objective(self):
        rng = torch.Generator().manual_seed(425)
        x = torch.randn(52, 19, generator=rng, dtype=torch.double)
        y = torch.randn(52, 7, generator=rng, dtype=torch.double)
        torch.testing.assert_close(context_fit.fit(x, y), c.correction(x, y))
        with self.assertRaises(ValueError):
            context_fit.fit(x[:3], y)
        with self.assertRaises(ValueError):
            context_fit.fit(x * 0, y)
        p = torch.tensor([[0.5, 0.5], [0.0, 1.0]])
        q = torch.tensor([[0.25, 0.75], [1.0, 0.0]])
        self.assertEqual(context_fit.distance(p, q), [0.25, 1.0])

    def test_earlier_position_fit_restores_weights(self):
        from types import SimpleNamespace

        net = torch.nn.Module()
        net.layers = torch.nn.ModuleList([torch.nn.Module()])
        block = torch.nn.Sequential()
        block.add_module("down_proj", torch.nn.Linear(4, 256, bias=False))
        net.layers[0].mlp = block
        engine = SimpleNamespace(model=SimpleNamespace(model=net))
        w = block.down_proj.weight
        change = torch.randn_like(w)
        for arm in ("context", "rotation"):
            expected = change if arm == "context" else change.roll(128, 0)
            with context_fit.apply(engine, {0: change}, arm):
                torch.testing.assert_close(block.down_proj.weight, w + expected)
            self.assertIs(w, block.down_proj.weight)
        with (
            self.assertRaises(ValueError),
            context_fit.apply(engine, {0: change * 0}, "context"),
        ):
            self.fail("Null change accepted")
        self.assertIs(w, block.down_proj.weight)

    def test_position_substitution_excludes_padding_from_error(self):
        x = torch.zeros((2, 5, 3))
        y = torch.ones_like(x)
        idx = torch.arange(2)
        pos = torch.tensor([1, 3])
        last = positions.choose(x, y, idx, pos, "last")
        prior = positions.choose(x, y, idx, pos, "prior")
        self.assertEqual(last.sum(), 6)
        self.assertTrue(torch.equal(last[idx, pos], y[idx, pos]))
        self.assertTrue(
            torch.equal(last + prior, positions.choose(x, y, idx, pos, "all"))
        )
        self.assertFalse(x.any())
        y[0, 2:] = 800
        y[1, 4:] = 800
        measured = positions.discrepancies(x, y, y * 0.5, pos)
        torch.testing.assert_close(measured, torch.tensor([6.0, 1.5, 12.0, 3.0]))
        with self.assertRaises(ValueError):
            positions.choose(x, y, idx, pos, "invalid")

    def test_new_problem_family_is_disjoint(self):
        earlier = {q for k in c.SPLITS for q, _ in c.cases(k)}
        fresh = {q for q, _ in c.cases("product")}
        self.assertEqual(len(fresh), 32)
        self.assertFalse(earlier & fresh)
        self.assertNotIn("product", c.SPLITS)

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
        with (
            self.assertRaisesRegex(ValueError, "rollback"),
            c.edit(a, saved, [0], False),
        ):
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
