from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import rule_anchor_trial as t
import rule_product_alone as alone
import rule_product_digits as d
import rule_product_groups as g
import rule_product_trade as r
import rule_product_trade_report as report


def layout():
    return [[23, 25, 26, 27, 28, 29, 30, 31, 32] for _ in range(26)]


def selection():
    arms = {
        str(i): [[[i, i], [0, 0]], [[0, 0], [0, 0]], [[0, 0], [0, 0]]]
        for i in range(32)
    }
    return g.select(arms)


class Trade(TestCase):
    def test_swapped_and_absent_are_distinct(self):
        def arm(value, flags):
            return [[value] * 4, flags]

        baseline = arm(2, [1, 1, 0, 0])
        alternative = arm(-1, [0, 1, 0, 1])
        absent = arm(1, [1, 0, 1, 1])
        self.assertEqual(
            report.presence([baseline, alternative, absent]),
            ["+1.0000", "+1.000 to +1.000", "-2.0000", 1, 2],
        )

    @patch.object(r.narrow, "layout", layout)
    def test_rank(self):
        chosen = selection()
        self.assertEqual(
            chosen,
            {
                "restore-high": [29, 30, 31],
                "restore-low": [23, 25, 26],
                "remove-low": [0, 1, 2],
                "remove-high": [21, 22, 24],
            },
        )
        for name in r.ARMS:
            ids, cols = g.edit(name, chosen)
            plans, sizes, c = r.plan(name, chosen)
            self.assertEqual(c, cols)
            self.assertEqual(
                [i for i in range(33) if i not in plans[23][name]["drop"]], ids
            )
            self.assertEqual(len(ids), 21 if name == "trim-only" else 24)
            self.assertEqual(cols.count(None), 0 if name == "trim-only" else 3)
            self.assertEqual(sum(sizes), 600 + len(ids))
            self.assertNotIn(32, ids)
        chosen["restore-high"] = [3, 30, 31]
        self.assertRaises(ValueError, g.edit, "trade-high", chosen)

    def test_jobs(self):
        tests = list(d.jobs(r.ARMS))
        self.assertEqual(len(tests), 5)
        self.assertTrue(all(r.DONE in j.requires for j in tests))
        for i, j in enumerate(alone.jobs(r.ARMS)):
            self.assertIn(tests[i].marker, j.requires)
            self.assertIn(alone.marker("teacher"), j.requires)
        self.assertEqual(len(list(t.deployments(r, t.TRADE_RESET))), 17)
        for a in r.ARMS:
            self.assertIn(t.marker("shield", "fresh"), t.job(a, "fresh").requires)
            self.assertEqual(alone.paths(a), (r.model(a), r.path(a)))

    def test_groups_equal_physical_gather(self):
        import torch
        import torch.nn.functional as nn

        torch.manual_seed(612)
        x = torch.randn(6, 7)
        gate, up, down = torch.randn(12, 7), torch.randn(12, 7), torch.randn(7, 12)
        a, b = torch.randn(3, 8), torch.randn(7, 3)
        keep = [1, 2, 3, 5]
        removed = [0, 4]

        def gather(groups):
            return [2 * i + j for i in groups for j in (0, 1)]

        z = nn.silu(nn.linear(x, gate)) * nn.linear(x, up)
        terms = g.vectors(
            x,
            z[:, gather(keep)],
            (gate, up, down),
            down[:, gather(keep)],
            (a, b),
            keep,
            removed,
            2,
        )
        for order in (keep, [0, 1, 4, 5], [2, 3]):
            cols = [keep.index(i) if i in keep else None for i in order]
            narrowed = r.remap(a, cols, 2)
            ids = gather(order)
            actual = nn.linear(z[:, ids], down[:, ids] + 2 * b @ narrowed)
            torch.testing.assert_close(
                actual, sum(terms[i] for i in order), atol=2e-5, rtol=2e-5
            )

    def test_cached_contrast(self):
        import torch
        from torch import nn

        torch.manual_seed(98)

        class Mlp(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = nn.Linear(5, 8, bias=False)
                self.up_proj = nn.Linear(5, 8, bias=False)
                self.down_proj = nn.Linear(8, 5, bias=False)

            def forward(self, x):
                return self.down_proj(
                    nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
                )

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = Mlp()

            def forward(self, x):
                return x + self.mlp(x)

        class Body(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([Layer(), Layer()])
                self.norm = nn.LayerNorm(5)

            def forward(self, input_ids, use_cache):
                for layer in self.layers:
                    input_ids = layer(input_ids)
                return SimpleNamespace(last_hidden_state=self.norm(input_ids))

        body = Body()
        e = SimpleNamespace(
            model=SimpleNamespace(model=body, lm_head=nn.Linear(5, 11, bias=False))
        )
        batch = (
            torch.randn(4, 4, 5),
            torch.stack([torch.arange(4), torch.full((4,), 3), torch.arange(4)]),
        )
        wide = torch.randn(12, 5), torch.randn(12, 5), torch.randn(5, 12)
        factors = torch.randn(2, 8), torch.randn(5, 2)
        with (
            torch.no_grad(),
            patch.object(g, "SITE", 0),
            patch.object(r.cut, "BLOCK", 2),
            patch.object(g, "partitions", return_value=([0, 1, 2, 3], [4, 5])),
            g.q.fit.attach(e, [0], [factors]),
        ):
            z, terms, replay = g.trace(e, batch, wide, factors)
            arms = g.probes([0, 2], True, terms, z, lambda x: x, replay)
            self.assertTrue(
                arms[2].equal(g.q.intervene(e, batch, 0, -terms[0] - terms[2]))
            )
            self.assertTrue(arms[0].equal(g.q.forward(e, batch)))
            self.assertFalse(arms[0].equal(arms[1]))
            missing = g.probes([4], False, terms, z, lambda x: x, replay)
            self.assertTrue(missing[2].equal(z))
            self.assertTrue(missing[0].equal(g.q.intervene(e, batch, 0, terms[4])))
