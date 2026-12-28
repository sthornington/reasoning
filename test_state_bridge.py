"""Check sign controls, last-position interventions, rollback and scheduled replays."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import layer_reserve as reserve
import state_bridge as b
import state_tools as tools


class Projection(unittest.TestCase):
    def test_stratified_margin_interval(self):
        from state_report import margin_interval

        values = [[{"margin": [float(i // 4) for i in range(16)]}]] * 2
        zero = [[{"margin": [0.0] * 16}]] * 2
        self.assertEqual(margin_interval(values, zero, 0), (1.5, 1.5, 1.5))
        self.assertRaises(ValueError, margin_interval, values[:1], zero[:1], 0)

    def test_deployments(self):
        quick = list(tools.jobs("direct", b.FILES))
        later = list(tools.jobs("deliberating", b.FILES))
        long = list(reserve.jobs(b.FILES))
        jobs = quick + later + long
        self.assertEqual(len({v.marker for v in jobs}), 12)
        self.assertIn(b.s.marker(b.SOURCE), b.job().requires)
        for k, start, extended, live in zip(b.FILES, quick, later, long, strict=True):
            for job in (start, extended, live):
                self.assertIn(b.DONE, job.requires)
            if k in b.EDITS:
                self.assertIn(quick[0].marker, start.requires)
            self.assertIn(start.marker, extended.requires)

    def test_reversed_difference_is_a_real_control(self):
        import torch

        pair = torch.tensor([[1.0, 2.0], [-1.0, 2.0]] * 8)
        other = torch.tensor([[0.0, 1.0]] * 2)
        y = (pair[:, :1], other[:, :1])
        x = (pair, other)
        pred = {k: pair @ b.solve(x, y, k).T for k in b.EDITS}
        self.assertGreater(float(pred["map-pair"][0]), 0.9)
        self.assertGreater(float(pred["map-level"][0]), 0.9)
        self.assertLess(float(pred["map-swap"][0]), -0.5)
        self.assertEqual(b.retained(pair, pair), [1.0, 1.0])
        self.assertEqual(b.retained(pair, torch.zeros_like(pair)), [0.0, 0.0])
        self.assertRaises(ValueError, b.solve, (pair[:3], other), y, "map-level")
        self.assertRaises(ValueError, b.solve, x, y, "other")

    def test_injection_and_capture(self):
        import torch

        layer = torch.nn.Linear(2, 2, bias=False)
        layer.weight.data.zero_()
        inputs = torch.tensor([[[1.0, 0.0], [0.0, 2.0]], [[3.0, 0.0], [0.0, 4.0]]])
        clean = layer(inputs)
        layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))]
        values = [torch.tensor([[1.0], [2.0]]), torch.tensor([1, 0])]
        coeff = [(torch.tensor([[1.0, 1.0]]), torch.tensor([[0.0], [1.0]]))]
        engine = SimpleNamespace(tok=SimpleNamespace(pad_token_id=0))
        with patch.object(b.s.n.base.core, "layers_of", return_value=layers):
            for swap in (False, True):
                with b.inject(engine, values, coeff, swap):
                    out = layer(inputs)
                    self.assertEqual(
                        out[:, :, 1].tolist(),
                        [[0, 4], [2, 0]] if swap else [[0, 2], [4, 0]],
                    )
                self.assertTrue(torch.equal(clean, layer(inputs)))
            with (
                self.assertRaisesRegex(ValueError, "Unmatched diagnostic"),
                b.inject(engine, values, coeff, False),
            ):
                pass
            self.assertTrue(torch.equal(clean, layer(inputs)))

            def forward(**kw):
                return layer(inputs)

            with (
                patch.object(b.s.n.base.core, "backbone_of", return_value=forward),
                patch.object(
                    b.s.n.transfer,
                    "batch",
                    return_value=(None, (torch.tensor([0, 1]), values[-1], None)),
                ),
            ):
                prompts = [[[1, 2], [3]], [[4, 5], [6]]]
                y = b.capture(engine, prompts, coeff)
                self.assertEqual(y[0][0].tolist(), [[2.0], [3.0]])
                self.assertEqual(y[0][1].tolist(), [[2.0], [3.0]])
            self.assertFalse(layer._forward_pre_hooks)
