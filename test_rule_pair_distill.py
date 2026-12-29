from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import patch

import rule_pair_distill as p

try:
    import torch
except ImportError:
    torch = None


def lessons():
    tools = []
    for i in range(12):
        label = 4 + int(i in (8, 10, 11))
        tools.append(([i + 3, 6, 7], [label, 2]))
    puzzles = [([n, 5, 4], [8, 35, 5 + (n % 2), 2]) for n in range(4, 8)]
    return [tools, puzzles]


class Distill(TestCase):
    def test_first_changed_answer(self):
        tools, puzzles = lessons()
        self.assertEqual(
            p.align(puzzles, "puzzles"), [(0, 4, 1, 4, 2, True), (2, 4, 3, 4, 2, True)]
        )
        self.assertEqual(
            [v[-1] for v in p.align(tools, "tools")],
            [False, False, True, False, True, True],
        )
        puzzles[0][1][0] = 2
        self.assertRaises(ValueError, p.align, puzzles, "puzzles")
        self.assertRaises(ValueError, p.align, tools[:-1], "tools")
        self.assertRaises(ValueError, p.align, tools, "other")

    def test_schedule_rejects_overlap(self):
        rows = []
        for i in range(44):
            step = lessons()
            for g in step:
                for k, (x, _) in enumerate(g):
                    x.insert(0, 100 * i + (0 if g is step[0] else 20) + k)
            rows.append(step)
        self.assertRaises(ValueError, p.schedule, rows)
        for i in range(6):
            rows[i][0][0] = rows[38 + i][0][0]
        fit, check = p.schedule(rows)
        self.assertEqual(fit, rows[6:38])
        self.assertEqual(check, rows[38:])
        self.assertFalse(
            {tuple(x) for r in fit for g in r for x, _ in g}
            & {tuple(x) for r in check for g in r for x, _ in g}
        )

    def test_diagnostic_counts(self):
        counts = {"same": 18, "change": 18, "logic": 6, "riddle": 6}
        data = {k: [[True, False, 0.2, 0.7]] * n for k, n in counts.items()}
        p.validate_diagnostics(data)
        data["logic"][0] = [False, True, 1.0, 1.0]
        self.assertRaises(ValueError, p.validate_diagnostics, data)
        data["logic"][0] = [True, True, 1.0, float("nan")]
        self.assertRaises(ValueError, p.validate_diagnostics, data)

    def test_band_order_accounts_for_damage(self):
        with patch.object(p.anchor, "SITES", list(range(4))):
            before = {"selection": {"base": {"z": [[1, True]]}}}
            data = {"deployed": {p.PARENT: {"z": [[0, False]]}}}
            for k in ["drop", "restore"]:
                data[k] = {str(i): {"z": [[1, True]]} for i in range(4)}
            with (
                patch.object(p.mix, "SIZES", {"z": 1}),
                patch.object(
                    p.audit,
                    "site_table",
                    side_effect=[
                        [0, 12, 0, 18],
                        [0, 7, 0, 1],
                        [0, 8, 0, 2],
                        [0, 2, 0, 3],
                    ],
                ),
            ):
                self.assertEqual(p.bands(before, data), {"high": [2], "low": [0]})

    @skipIf(torch is None, "requires torch")
    def test_gradient_and_direction(self):
        state = torch.randn(4, 5, 8, requires_grad=True)
        index = torch.tensor([[0, 3, 1, 3], [2, 3, 3, 3]]).T
        movement = p.direction(state, index)
        self.assertTrue(torch.equal(-movement, p.direction(state, index[[2, 3, 0, 1]])))
        actual = {1: movement, 2: -movement}
        teacher = {1: torch.randn_like(movement), 2: torch.randn_like(movement)}
        sites = {"high": [1], "low": [2]}
        losses = [p.auxiliary(m, actual, teacher, sites) for m in p.METHODS]
        grads = [
            torch.autograd.grad(loss, state, retain_graph=True)[0] for loss in losses
        ]
        self.assertEqual(losses[1].item(), 0)
        self.assertTrue(torch.equal(grads[0], -grads[2]))
        self.assertTrue(torch.count_nonzero(grads[0]))
        self.assertEqual(torch.count_nonzero(grads[1]), 0)
        self.assertFalse(grads[0][:, 4].any())

    @skipIf(torch is None, "requires torch")
    def test_training_dispatch_with_tiny_frozen_causal_model(self):
        nn = torch.nn
        torch.manual_seed(1001)

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.down_proj = nn.Linear(8, 8)

            def forward(self, x):
                return x + self.mlp.down_proj(x.cumsum(1) / 8)

        class Body(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(40, 8)
                self.layers = nn.ModuleList([Block(), Block()])

            def forward(self, input_ids, use_cache):
                x = self.embed(input_ids)
                for layer in self.layers:
                    x = layer(x)
                return SimpleNamespace(last_hidden_state=x)

        model = nn.Module()
        model.model = Body()
        model.lm_head = nn.Linear(8, 40)
        model.requires_grad_(False)
        engine = SimpleNamespace(model=model)

        def pack(engine, examples):
            return p.q.m.nt.transfer.batch(examples, 0, "cpu")

        sites = {"high": [1], "low": [0]}
        batches = [lessons()] * 2
        weights = [(torch.randn(4, 8) * 0.2, torch.randn(8, 4) * 0.2) for _ in range(2)]
        with (
            patch.object(p.q, "pack", pack),
            patch.object(p.anchor, "SITES", [0, 1]),
            torch.no_grad(),
        ):
            refs = p.teach(engine, batches, [0, 1])
            prior = p.diagnostic(engine, batches, refs, sites)
            trained = []
            for method in p.METHODS:
                vals, hist = p.train(engine, method, weights, batches, refs, sites)
                self.assertEqual(len(hist), 2)
                self.assertTrue(all(x.isfinite().all() for pair in vals for x in pair))
                trained.append(vals)
                self.assertEqual(p.diagnostic(engine, batches, refs, sites), prior)
            self.assertTrue(
                any(
                    not torch.equal(v, w)
                    for ab, xy in zip(trained[0], trained[1])
                    for v, w in zip(ab, xy)
                )
            )
        self.assertTrue(all(v.grad is None for v in model.parameters()))
