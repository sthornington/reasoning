"""Check paired activation interpolation, the effect of earlier hooks and controls."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import gate_trial
import layer_reserve as z
import order_reflect as o
import work_repeat as rep


class Reflection(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(733)
        self.x = torch.randn(24, 64, generator=g)
        self.w = torch.randn(32, 64, generator=g)
        self.params = (
            torch.randn(o.d.RANK, 64, generator=g) * 0.04,
            torch.randn(32, o.d.RANK, generator=g) * 0.04,
        )

    def test_affine_effect_and_controls(self):
        x = self.x
        correction, error = o.fit_pair(x, self.w, self.params)
        self.assertLess(max(error), 1e-5)
        original = x @ self.w.T + o.d.adapter(x, *self.params)
        delta = original[torch.arange(24) ^ 1] - original
        for strength in o.STEPS.values():
            a, b = o.expand([self.params], {0: correction}, strength)[0]
            self.assertEqual(a.shape[0], o.RANK)
            result = x @ self.w.T + o.d.adapter(x, a, b)
            torch.testing.assert_close(
                result, original + strength * delta, rtol=1e-4, atol=2e-5
            )
            torch.testing.assert_close(
                result[::2] + result[1::2],
                original[::2] + original[1::2],
                rtol=1e-4,
                atol=2e-5,
            )
        self.assertEqual(o.SCALE, o.ALPHA / o.RANK)
        self.assertRaises(ValueError, o.expand, [self.params], {0: correction}, 3.0)
        self.assertRaises(ValueError, o.fit_pair, x[:22], self.w, self.params)
        with self.assertRaises((ValueError, RuntimeError)):
            o.fit_pair(torch.zeros_like(x), self.w, self.params)

    @torch.no_grad()
    def test_two_sequential_exchanges(self):
        # Later sites must learn from the first intervention's live inputs.
        mods = [nn.Linear(64, 64, bias=False) for _ in range(2)]
        layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=m)) for m in mods]
        p = (self.params[0], torch.zeros(64, o.d.RANK))
        x = torch.stack((self.x.square(), self.x), 1)
        ends = torch.ones(24, dtype=torch.long)

        def run():
            return mods[1](mods[0](x))

        base = run()
        saved = {}
        with (
            patch.object(o.s.n.base.core, "layers_of", return_value=layers),
            o.positions(layers, ends, [0, 1], capture=saved),
            o.f.h.exchange(None, [0, 1], ends),
        ):
            desired = run()
        torch.testing.assert_close(saved[0], self.x)
        torch.testing.assert_close(saved[1], mods[0](self.x)[torch.arange(24) ^ 1])
        extra = {i: o.fit_pair(saved[i], mods[i].weight, p)[0] for i in range(2)}
        with o.positions(layers, ends, [0, 1], extra=extra):
            torch.testing.assert_close(run(), desired, rtol=2e-4, atol=2e-5)
        self.assertTrue(torch.equal(base, run()))
        self.assertTrue(
            all(not m._forward_hooks and not m._forward_pre_hooks for m in mods)
        )

    def test_independent_prompts_and_file_routing(self):
        panels = o.panels()
        self.assertEqual(len(panels), 7)
        for key, (prompts, labels) in panels.items():
            if key == "training":
                continue
            self.assertEqual(len(labels), 12)
            for first, second in zip(prompts[::2], prompts[1::2], strict=True):
                self.assertEqual(first[0], second[0])
                self.assertNotEqual(first[1], second[1])
                self.assertCountEqual(first[1].splitlines(), second[1].splitlines())
        for k in o.rep.PANELS:
            self.assertEqual(panels["New names" + k][1], panels["Independent" + k][1])
        for kind in o.f.MODELS:
            self.assertEqual(len(o.arms(kind)), 4)
            self.assertIn(o.rep.marker(kind), o.job(kind).requires)
            for key in o.arms(kind):
                self.assertIn(key, gate_trial.FILES)
                self.assertIn(key, rep.FILES)
                self.assertIn(o.marker(kind), next(z.jobs([key])).requires)
                self.assertIn(
                    o.marker(kind), next(gate_trial.t.jobs("direct", [key])).requires
                )
                self.assertEqual(z.adapter_base(key), o.f.model(o.f.arms(kind)[0]))


if __name__ == "__main__":
    unittest.main()
