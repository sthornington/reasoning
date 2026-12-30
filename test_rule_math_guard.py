from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import patch

import rule_math_guard as g
import rule_math_guard_report as report

try:
    import torch
except ImportError:
    torch = None


class Guard(TestCase):
    def test_retention_uses_the_same_cases_at_each_budget(self):
        self.assertEqual(
            report.changes({1, 2, 3, 4}, {4, 5, 6, 7, 8}, {2, 4, 7}, {1, 2, 5, 9}),
            [5, 4, 3, 1, 2, 3],
        )

    def test_new_examples_exclude_reverse_operands_and_exchange(self):
        from rule_product_alone import keys

        prior = set(g.calc.reserved())
        for a, b, *_ in g.calc.histories():
            prior.update(keys(a, b))
        self.assertEqual(len(g.examples()), 160)
        for x, y in g.examples():
            pair = keys(x, y)
            self.assertFalse(prior & pair)
            self.assertLess(y % 10, 9)
            self.assertTrue(100 <= x * y < x * (y + 1) < 1000)
            prior.update(pair)

    def test_reports_count_changed_wrong_predictions_and_whole_pairs(self):
        old = [([1, 0, 2], [1, 1, 4]), ([1], [0])]
        new = [([0, 1, 5], [1, 1, 4]), ([0], [0])]
        self.assertEqual(g.score_tools(old, new), [4, 1, 2, 2, 1, 4, 1])
        self.assertRaises(ValueError, g.score_tools, old, new[::-1])
        rows = [[True] * 3] * 3 + [[True, False, True]]
        self.assertEqual(report.summary(rows), [4, 3, 4, 3, 1])
        data = {k: [90, 81, 81, 3, 3, 7, 20] for k in g.PROBES}
        g.validate_tools(data)
        data["reserved"][5] = 5
        self.assertRaises(ValueError, g.validate_tools, data)

    def test_registries_and_dispatch(self):
        import campaign
        import rule_anchor_trial as t
        import rule_budget_panel as panel
        import rule_product_alone as products
        import rule_transfer_work as work

        jobs = list(campaign.sequence_jobs())
        markers = [j.marker for j in jobs]
        self.assertEqual(markers.count(g.DONE), 1)
        for k in g.ARMS:
            self.assertEqual(t.family(k), (g, g.reset))
            self.assertEqual(products.paths(k), (g.model(k), g.path(k)))
            self.assertEqual(work.files(k), products.paths(k))
            for target in (
                products.marker(k),
                t.marker(k, "direct"),
                t.marker(k, "year"),
                t.marker(k, "fresh"),
                t.marker(k, "locked"),
                panel.marker(k),
                work.marker(k),
            ):
                self.assertEqual(markers.count(target), 1)
                self.assertLess(markers.index(g.DONE), markers.index(target))
            self.assertLess(
                markers.index(work.marker(g.PARENT)), markers.index(work.marker(k))
            )

    @skipIf(torch is None, "requires torch")
    def test_matched_factor_projection_does_not_change_output_basis(self):
        torch.manual_seed(731)
        x = torch.randn(4, 120).half()
        y = (torch.randn(48, 4) * torch.tensor([1.0, 2.0, 3.0, 7.0])).half()
        a = x + (0.4 * torch.randn_like(x))
        space, _ = g.anchor.basis(torch.randn(37, 120))
        old, new = [(x, y)], [(a, y)]
        u = g.measures(old, new, [space], False)[0]
        self.assertAlmostEqual(
            u[0], 2 * float((y.float() @ (a.float() - x.float())).norm()), delta=0.0002
        )
        for shuffle in (False, True):
            fitted = g.matched(old, new, [space], shuffle)
            v = g.measures(old, fitted, [space], False)[0]
            self.assertAlmostEqual(v[0] / u[0], 1, delta=0.005)
            if shuffle:
                self.assertGreater(v[1], 0.1)
            else:
                self.assertLess(v[1], 0.003)
        self.assertRaises(ValueError, g.matched, old, [(a, y + 1)], [space], False)

    @skipIf(torch is None, "requires torch")
    def test_training_on_frozen_tiny_model_and_rollback(self):
        nn = torch.nn
        torch.manual_seed(925)

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.down_proj = nn.Linear(24, 24)

            def forward(self, x):
                return x + self.mlp.down_proj(x.cumsum(1) / 5)

        class Body(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(40, 24)
                self.layers = nn.ModuleList([Block(), Block()])

            def forward(self, input_ids, use_cache):
                x = self.embed(input_ids)
                for layer in self.layers:
                    x = layer(x)
                return SimpleNamespace(last_hidden_state=x)

        model = nn.Module()
        model.model = Body()
        model.lm_head = nn.Linear(24, 40)
        model.requires_grad_(False)
        engine = SimpleNamespace(model=model)

        def pack(engine, examples):
            return g.q.m.nt.transfer.batch(examples, 0, "cpu")

        group = [([1, i + 3, 7], [10, i + 10, 7]) for i in range(8)]
        train = [group] * 4
        prior = [
            (torch.randn(4, 24).half() * 0.02, torch.randn(24, 4).half() * 0.02)
            for _ in range(2)
        ]
        tested = {}
        with (
            patch.object(g.q, "pack", pack),
            patch.object(g.stage, "batch", pack),
            patch.object(g.anchor, "SITES", [0, 1]),
            patch.object(g, "STEPS", 4),
            torch.no_grad(),
        ):
            teacher = g.stage.Training(engine, train).teacher
            with g.fit.attach(engine, g.anchor.SITES, prior):
                before = g.predictions(engine, [group])
                protection = [([19, 17], [11, 2]), ([13, 18], [25, 2])]
                bases, _ = g.anchor.collect(
                    engine, pack(engine, protection), protection, sites=g.anchor.SITES
                )
            for mode in (g.JOINT, g.READ, g.THROUGHOUT):
                fitted, hist = g.train(engine, prior, train, teacher, mode, bases)
                tested[mode] = hist[0]
                self.assertEqual(len(hist), 4)
                self.assertEqual(
                    mode == g.JOINT,
                    any(
                        not b.equal(y)
                        for (a, b), (x, y) in zip(fitted, prior, strict=True)
                    ),
                )
                if mode == g.THROUGHOUT:
                    self.assertLess(
                        max(c[1] for c in g.measures(prior, fitted, bases, False)), 0.03
                    )
                with g.fit.attach(engine, g.anchor.SITES, prior):
                    self.assertEqual(g.predictions(engine, [group]), before)
            self.assertEqual(len({tuple(row) for row in tested.values()}), 1)
        self.assertTrue(all(v.grad is None for v in model.parameters()))
