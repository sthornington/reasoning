"""Numerical and structural checks on the single-direction GGUF adapters."""

import tempfile
import unittest
from pathlib import Path

import torch

import gate_export as x
import gate_trial
import layer_reserve as z
import state_tools as st


class DirectionExport(unittest.TestCase):
    def test_deployed_scaling(self):
        rng = torch.Generator().manual_seed(72352)
        a, b, w, axis = [
            torch.randn(*shape, generator=rng)
            for shape in ((8, 17), (23, 8), (23, 17), (17,))
        ]
        axis /= axis.norm()
        scale = x.d.ALPHA / x.d.RANK
        self.assertEqual(scale, x.ALPHA / x.RANK)
        old = w + scale * (b @ a)
        for sign in (-1, 0, 1):
            u, v = x.augment((a, b), w, axis, sign)
            self.assertTrue(torch.equal(u[:8], a))
            self.assertTrue(torch.equal(v[:, :8], b))
            target = old + sign * (old @ axis)[:, None] * axis
            torch.testing.assert_close(
                w + x.ALPHA / x.RANK * (v @ u), target, atol=1e-5, rtol=1e-5
            )
        self.assertRaises(ValueError, x.augment, (a, b), w, axis * 2, -1)
        self.assertRaises(ValueError, x.augment, (a, b), w, axis, 2)

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            g = x.d.base.tensors.library()
            file = Path(root) / "test.gguf"
            a, b, w = [
                torch.rand(*shape).half() for shape in ((8, 64), (128, 8), (128, 64))
            ]
            pair = x.augment((a, b), w, torch.ones(64) / 8, 1)
            [loaded] = x.d.export(g, file, [pair], layers=[x.INDEX], alpha=x.ALPHA)
            self.assertTrue(
                all(torch.equal(i, j) for i, j in zip(pair, loaded, strict=True))
            )
            self.assertEqual(
                g.GGUFReader(str(file)).fields[g.Keys.Adapter.LORA_ALPHA].contents(),
                18.0,
            )

    def test_trials(self):
        self.assertEqual(len({v for rows in x.prompts().values() for v in rows}), 96)
        for k in x.EDITS:
            self.assertIn(k, gate_trial.FILES)
            self.assertEqual(st.adapter_files(k), (x.b.path(x.b.BASE), x.path(k)))
            self.assertEqual(z.adapter_base(k), x.b.path(x.b.BASE))
            self.assertIn(x.DONE, next(st.jobs("direct", (k,))).requires)
            self.assertIn(x.DONE, next(z.jobs((k,))).requires)

    def test_collapsed_orders(self):
        data = {
            name: {"margins": [i] * 6}
            for i, name in enumerate(("A first", "A last", "B first", "B last"))
        }
        self.assertEqual(x.pooled(data), [0.5] * 6 + [2.5] * 6)
        data["B first"]["margins"].pop()
        self.assertRaises(ValueError, x.pooled, data)
