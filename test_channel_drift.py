"""Check activation and weight replay with a real small gated network on CPU."""

import unittest
from types import SimpleNamespace

import torch

import campaign
import channel_drift as d
from test_channel_source import Body


class Short(Body):
    def forward(self, input_ids, use_cache=False):
        y = super().forward(input_ids, use_cache)
        return SimpleNamespace(
            last_hidden_state=torch.nn.functional.layer_norm(y, (5,))
        )


class Drift(unittest.TestCase):
    @torch.no_grad()
    def test_exact_endpoints_and_hook_cleanup(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(828)
            net = Short().bfloat16()
            x = torch.randn(6, 4, 5).bfloat16()
            gains = torch.rand(2, 10) + 0.5
        batch = x, (torch.arange(6), torch.arange(6) % 4)
        base = d.trace(net, batch)
        self.assertEqual(base.shape, (3, 6, 5))
        for stage in ("up", "fold", "activation"):
            self.assertTrue(
                torch.equal(
                    base, d.trace(net, batch, stage, gains=torch.ones_like(gains))
                )
            )
        weights = [
            (None, (v.mlp.up_proj.weight.float() * g[:, None]).bfloat16(), None)
            for v, g in zip(net.layers, gains, strict=True)
        ]
        direct = d.a.intervention(net, batch, gains)
        target = d.trace(net, batch, "activation", gains=gains)
        self.assertTrue(torch.equal(direct, target[-1]))
        folded = d.trace(net, batch, "fold", gains=gains)
        packed = d.trace(net, batch, "packed", gains=gains, weights=weights)
        self.assertTrue(torch.equal(folded, packed))
        self.assertFalse(torch.equal(base, packed))
        self.assertTrue(torch.equal(base, d.trace(net, batch)))
        energy = [d.x.differences(v).square().sum(1).tolist() for v in base]
        ref = d.x.differences(base[-1])
        saved = {
            "activation": d.x.losses(direct, ref),
            "losses": d.x.losses(packed[-1], ref),
            "rounding": d.x.losses(packed[-1], d.x.differences(direct)),
        }
        rows = d.replay(net, batch, gains, weights, base, base, energy, saved)
        self.assertEqual(rows["Stored scales"], [0.0, 0.0, 0.0])
        self.assertEqual(len(rows["Full difference"]), 3)
        saved["activation"] = [-1]
        self.assertRaises(
            ValueError, d.replay, net, batch, gains, weights, base, base, energy, saved
        )
        self.assertTrue(torch.equal(base, d.trace(net, batch)))
        self.assertRaises(ValueError, d.trace, net, batch, "up", gains=gains[:1])

    def test_drift_requires_calibration_and_no_live_labels(self):
        tasks = list(campaign.plan())
        self.assertEqual(tasks.count(d.job()), 1)
        self.assertEqual(d.job().requires, (d.a.DONE,))
        self.assertLess(tasks.index(d.a.job()), tasks.index(d.job()))
