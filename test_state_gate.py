"""Structural, functional and numerical checks for the catalog interventions."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import layer_reserve
import state_gate as h
import state_protect as p
import state_tools as tools
import state_transfer


class Gate(unittest.TestCase):
    def test_matched_questions(self):
        for panel in h.PANELS:
            prompts = h.prompts(panel)
            self.assertEqual(len(prompts), 24)
            self.assertEqual(len(h.prompts(panel, True)), 12)
            for i in range(0, len(prompts), 4):
                a, b, c, d = [q.splitlines() for _, q in prompts[i : i + 4]]
                self.assertEqual(a[0], b[0])
                self.assertEqual(c[0], d[0])
                self.assertNotEqual(a[0], c[0])
                self.assertEqual(a[1:], c[1:])
                self.assertEqual(b[1:], d[1:])
                self.assertEqual(sum(x != y for x, y in zip(a, b, strict=True)), 1)
        for (_, a), (_, b) in zip(
            h.prompts("fresh first"), h.prompts("fresh last"), strict=True
        ):
            self.assertEqual(a.splitlines()[1:3], b.splitlines()[1:3][::-1])
        self.assertRaises(ValueError, h.prompts, "unknown")

    def test_balanced_choice(self):
        import torch

        with patch.object(h, "FACT", (0,)), patch.object(h, "WEB", (1,)):
            v = torch.tensor(
                [[0.0, 4.0, 0.0], [4.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]] * 6
            )
            result = h.measure(v)
            self.assertEqual(
                result, {"fact": 12, "web": 12, "groups": 6, "margins": [4.0] * 6}
            )
            bias = v.clone()
            bias[:, 0] += 6
            self.assertEqual(h.delta(result, h.measure(bias)), [0.0] * 6)
            self.assertEqual(h.measure(bias)["groups"], 0)
            v[1, 2] += 10
            self.assertEqual(h.measure(v)["groups"], 5)
            self.assertEqual(h.measure(bias[:12], True)["fact"], 12)
            self.assertRaises(ValueError, h.measure, bias[:12])

    def test_selection(self):
        values = list(range(h.m.N))
        indices = h.choose(values)
        self.assertEqual(indices, h.choose(values))
        self.assertEqual(indices["strong"], values[-4:])
        self.assertEqual(indices["quiet"], values[:4])
        self.assertRaises(ValueError, h.choose, values[:-1])
        self.assertRaises(ValueError, h.choose, values[:-1] + [float("nan")])

    def test_exchange_only_final_position(self):
        import torch

        x = torch.arange(24 * 3).view(24, 3, 1)
        ends = torch.arange(24) % 3
        layer = torch.nn.Identity()
        layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))]
        with patch.object(h.s.n.base.core, "layers_of", return_value=layers):
            with h.exchange(None, [0], ends):
                changed = layer(x)
                for i in range(24):
                    self.assertEqual(changed[i, ends[i]], x[i ^ 1, ends[i ^ 1]])
                    self.assertEqual(
                        changed[i, (ends[i] + 1) % 3], x[i, (ends[i] + 1) % 3]
                    )
            self.assertTrue(torch.equal(layer(x), x))
            self.assertFalse(layer._forward_pre_hooks)

    def test_rank_deficient_guard(self):
        import torch

        x = torch.tensor([[1.0, 0, 0, 0, 0], [0.0, 1, 0, 0, 0], [1.0, 1, 0, 0, 0]])
        q = p.basis(x)
        self.assertEqual(q.shape, (5, 2))
        delta = torch.arange(10).reshape(2, 5).float()
        repaired = p.project(delta, q)
        torch.testing.assert_close(repaired @ x.T, torch.zeros((2, 3)))
        torch.testing.assert_close(repaired[:, 2:], delta[:, 2:])
        torch.testing.assert_close(p.project(repaired, q), repaired)
        self.assertRaises(ValueError, p.basis, torch.zeros_like(x))

    def test_drift_on_fixed_inputs(self):
        import torch

        init = [(torch.eye(2), torch.eye(2))]
        other = [(torch.diag(torch.tensor([2.0, 1.0])), torch.eye(2))]
        self.assertEqual(p.drift(other, init, {0: torch.tensor([[0.0, 1.0]])}), [0.0])
        self.assertEqual(p.drift(other, init, {0: torch.tensor([[1.0, 0.0]])}), [1.0])

    def test_independent_export_paths(self):
        jobs = list(p.jobs())
        self.assertEqual(len(jobs), len(p.FILES))
        for k, fit in zip(p.FILES, jobs, strict=True):
            self.assertIn(h.DONE, fit.requires)
            self.assertEqual(fit.marker, p.marker(k))
            self.assertNotEqual(p.path(k), h.sites.path(h.PARENT))
            tool = next(tools.jobs("direct", [k]))
            self.assertIn(fit.marker, tool.requires)
            self.assertIn(tools.marker(h.PARENT, "direct"), tool.requires)
            self.assertIn(tool.marker, next(tools.jobs("deliberating", [k])).requires)
            long = next(layer_reserve.jobs([k]))
            self.assertIn(fit.marker, long.requires)
            self.assertIn(long.marker, next(state_transfer.trials([k])).requires)

    def test_narrow_fits_keep_narrow_paths(self):
        import state_native as n

        for k, fit in zip(n.FILES, n.jobs(), strict=True):
            self.assertEqual(fit.marker, n.marker(k))
            self.assertIn(n.b.DONE, fit.requires)
            self.assertIn(n.s.marker(k.removeprefix("native-")), fit.requires)
            self.assertIn(k, layer_reserve.EDITS)
            self.assertEqual(tools.adapter_files(k), (n.b.path(n.b.BASE), n.path(k)))
            self.assertEqual(layer_reserve.adapter_base(k), n.b.path(n.b.BASE))
            self.assertNotEqual(
                layer_reserve.adapter_base(k), layer_reserve.adapter_base("site-shift")
            )
            checks = next(layer_reserve.jobs([k]))
            self.assertIn(fit.marker, checks.requires)
            self.assertIn(checks.marker, next(state_transfer.trials([k])).requires)
            quick = next(tools.jobs("direct", [k]))
            self.assertIn(fit.marker, quick.requires)
            self.assertIn(tools.marker(n.b.BASE, "direct"), quick.requires)
