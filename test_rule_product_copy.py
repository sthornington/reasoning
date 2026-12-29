import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rule_anchor_trial as t
import rule_exchange_report as exchange
import rule_product_copy_report as r
import rule_product_digits as d
import rule_product_files as f
import rule_product_map as q


class Product(unittest.TestCase):
    def test_complete_numbers(self):
        self.assertEqual(
            exchange.numbers(q.ex.steps.tokens("423. 03 6")), {"423", "03", "6"}
        )
        target = q.ex.steps.tokens("23")
        self.assertEqual(d.flags(target + [2], target), [True, True])
        self.assertEqual(d.flags(target + [1054], target), [True, False])
        self.assertEqual(d.flags([target[0], 2], target), [True, False])
        self.assertEqual(d.flags([2], target), [False, False])
        self.assertRaises(ValueError, d.flags, [2, 2], target)

    def test_operands(self):
        pairs = q.examples()
        self.assertEqual(len(pairs), 64)
        self.assertEqual(
            len({tuple(sorted((a, b + j))) for a, b in pairs for j in (0, 1)}), 128
        )
        for a, b in pairs:
            x, y = str(a * b), str(a * (b + 1))
            self.assertEqual(len(x), 3)
            self.assertEqual(x[0], y[0])
            self.assertNotEqual(x[1], y[1])
            self.assertLess(b % 10, 9)
        self.assertEqual(d.answers("check"), d.answers("wording"))
        self.assertNotEqual(d.answers("check"), d.answers("discovery"))

    def test_sites_and_equal_capacity(self):
        selected = q.winners({i: float(i) for i in q.CANDIDATES})
        self.assertEqual(selected["high"], q.CANDIDATES[3::4])
        self.assertEqual(selected["low"], q.CANDIDATES[::4])
        costs = [
            [i, [1, 5, 9], 0.001, 0.002]
            for i in q.LAYERS
            if i not in selected["high"] + selected["low"]
        ]
        base = {"bytes": 1600000000, "parameters": 2600000000}
        for name in f.ARMS:
            plans, sizes, cols = f.groups(name, selected, costs, [list(range(9))] * 26)
            self.assertEqual(sizes.count(33), 4)
            self.assertEqual(len(cols), 12 if name.startswith("product") else 0)
            for i, c in cols.items():
                self.assertEqual(set(c), set(range(24)) - {1, 5, 9})
                self.assertEqual(plans[i][name]["drop"], [*range(9), 10, 14, 18])
            self.assertEqual(f.cost(base, sizes) == base, name.startswith("product"))
        self.assertRaises(ValueError, q.winners, {})
        self.assertEqual(
            q.contrast([([2, 0, 0, -2], []), ([1, -1, 1, -1], [])]), [1.0, -1.0]
        )
        self.assertEqual(r.interval([0.5] * 32), "+0.500 to +0.500")

    def test_script_dependencies(self):
        study = list(t.deployments(f, t.PRODUCT_RESET))
        self.assertEqual(len(study), 14)
        self.assertTrue(all(f.DONE in v.requires for v in study))
        self.assertEqual(len(list(d.jobs())), 6)
        self.assertIn(t.marker("shield", "locked"), t.job(f.ARMS[0], "locked").requires)

    def test_swap_and_restore(self):
        import torch
        import torch.nn.functional as fn
        from torch import nn

        with (
            torch.random.fork_rng(devices=[]),
            torch.no_grad(),
            patch.object(q, "LAYERS", [0]),
            patch.object(q, "CANDIDATES", [0]),
        ):
            torch.manual_seed(142)

            class Native(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.gate_proj = nn.Linear(8, 12, bias=False)
                    self.up_proj = nn.Linear(8, 12, bias=False)
                    self.down_proj = nn.Linear(12, 8, bias=False)

                def forward(self, x):
                    return self.down_proj(fn.silu(self.gate_proj(x)) * self.up_proj(x))

            l = SimpleNamespace(mlp=Native())
            e = SimpleNamespace(
                model=SimpleNamespace(lm_head=nn.Linear(8, 11, bias=False))
            )

            def forward(input_ids, use_cache):
                return SimpleNamespace(last_hidden_state=input_ids + l.mlp(input_ids))

            batch = (
                torch.randn(4, 3, 8),
                torch.stack([torch.arange(4), torch.full((4,), 2), torch.arange(4)]),
            )
            original = (
                torch.randn(11, 8) * 0.3,
                torch.randn(11, 8) * 0.3,
                torch.randn(8, 11) * 0.3,
            )
            adapter = (torch.randn(2, 11) * 0.2, torch.randn(8, 2) * 0.2)
            small = (torch.randn(2, 12) * 0.1, torch.randn(8, 2) * 0.1)
            with (
                patch.object(q.core, "layers_of", return_value=[l]),
                patch.object(q.core, "backbone_of", return_value=forward),
            ):
                before = q.forward(e, batch)
                with q.fit.attach(e, [0], [small]):
                    z, delta, xs = q.captures(e, batch, ([original], {0: adapter}))
                    patched = q.intervene(e, batch, 0, delta[0])
                    tensors = q.core.remember(e)
                    self.assertEqual(tuple(xs[0].shape), (4, 12))
                    self.assertTrue(z.equal(q.forward(e, batch)))
                    survey, _ = q.survey(e, batch, ([original], {0: adapter}), [0])
                    self.assertEqual(len(q.contrast(survey["sites"]["0"])), 2)
                q.core.assign(l, original)
                with q.fit.attach(e, [0], [adapter]):
                    torch.testing.assert_close(patched, q.forward(e, batch))
                q.core.restore(e, tensors)
                self.assertTrue(before.equal(q.forward(e, batch)))
