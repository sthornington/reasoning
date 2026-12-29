"""Compare the channel normal equations, encoded scale edit and its intervention."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

import campaign
import capacity_live
import channel_amplitude as a
from test_channel_source import Body


class ChannelAmplitude(unittest.TestCase):
    def test_fit_to_lost_contribution_and_reject_wrong_rows(self):
        from types import SimpleNamespace

        g = torch.Generator().manual_seed(6421)
        inputs = torch.randn(2240, 10, generator=g)
        inputs[:, 9] = inputs[:, 2] * 0.3
        w = torch.randn(5, 10, generator=g)
        w[:, 9] = w[:, 2]
        up = torch.randn(10, 5, generator=g)
        keep = torch.arange(9)[None]
        wide = [(up, up, w)]
        cut = [(up[:9], up[:9], w[:, :9])]
        engine = SimpleNamespace(tok=None)
        with (
            patch.object(a.t, "calibration", return_value=(None, None)),
            patch.object(a.contrast, "positions", return_value=None),
            patch.object(a.pg, "capture", return_value=[inputs]),
        ):
            gains, stats = a.fit(engine, keep, wide, cut)
            for k in a.m.AMPLITUDE:
                self.assertEqual(gains[k].shape, (1, 9))
                self.assertEqual(int(gains[k].argmax()), 2)
                self.assertGreater(float(gains[k][0, 2]), 1.15)
                self.assertLess(max(stats[k][0]["errors"]), 0.09)
            self.assertRaises(ValueError, a.fit, engine, keep.flip(1), wide, cut)

    def test_ridge_uses_full_vector_and_normalized_group_weights(self):
        g = torch.Generator().manual_seed(1217)

        def draw(*shape):
            return torch.randn(*shape, generator=g, dtype=torch.double)

        w = draw(5, 8)
        w[:, 2] = 0
        rows = [(draw(n, 8), 0.2 * draw(n, 5)) for n in (13, 5, 7, 6)]
        for groups in (rows[:1], rows):
            x, y = [], []
            for i, (z, r) in enumerate(groups):
                d = r.norm() * (3**0.5 if i else 1)
                x.append(torch.einsum("ti,oi->toi", z, w).flatten(0, 1) / d)
                y.append(r.flatten() / d)
            x, y = torch.cat(x), torch.cat(y)
            gram = x.T @ x
            diag = gram.diag()
            penalty = 0.25 * diag.clamp_min(0.01 * diag.mean())
            expected = 1 + torch.linalg.solve(
                gram + torch.diag(penalty), x.T @ y
            ).clamp(-0.5, 0.5)
            self.assertTrue(
                torch.allclose(expected, a.solve(groups, w), atol=1e-10, rtol=1e-10)
            )
            self.assertEqual(float(expected[2]), 1)
        self.assertRaises(ValueError, a.solve, rows[:2], w)
        self.assertRaises(ValueError, a.solve, [(rows[0][0], rows[0][1] * 0)], w)

    def test_paired_and_rotated_fit_change_the_partners(self):
        g = torch.Generator().manual_seed(819)
        z = torch.randn(2240, 7, generator=g)
        r = torch.randn(2240, 4, generator=g)
        w = torch.randn(4, 7, generator=g)
        pairs = a.groups(z, r, False)
        rotated = a.groups(z, r, True)
        self.assertEqual([len(v) for v, _ in pairs], [2176, 32, 32, 48])
        self.assertTrue(torch.equal(pairs[0][0], rotated[0][0]))
        for matrix, idx in [(z, 0), (r, 1)]:
            self.assertTrue(torch.equal(pairs[1][idx][0], matrix[-64] - matrix[-63]))
            self.assertTrue(torch.equal(rotated[1][idx][0], matrix[-64] - matrix[-61]))
        self.assertFalse(torch.allclose(a.solve(pairs, w), a.solve(rotated, w)))

    def test_scale_fields_and_corruption(self):
        packed = np.arange(3 * 2 * 144, dtype=np.uint8).reshape(3, 2, 144)
        fields = packed[:, :, :4].view("<f2")
        fields[:] = np.array([0.0012, 0.0031], dtype="<f2")
        gains = np.array([0.5, 1, 1.5], "f4")
        changed = a.scaled(packed, gains, 512)
        self.assertEqual(a.verify_codes(packed, changed, gains, 512), 8)
        np.testing.assert_array_equal(changed[:, :, 4:], packed[:, :, 4:])
        expected = (fields.astype("f4") * gains[:, None, None]).astype("<f2")
        np.testing.assert_array_equal(changed[:, :, :4].view("<f2"), expected)
        for j in [0, 2, 4, 143]:
            bad = changed.copy()
            bad[0, 0, j] ^= 1
            self.assertRaises(ValueError, a.verify_codes, packed, bad, gains, 512)
        for g in [np.array([0.49, 1, 1]), np.ones(4), np.array([1, 1, np.nan])]:
            self.assertRaises(ValueError, a.scaled, packed, g, 512)

    @torch.no_grad()
    def test_causal_scaling_equals_up_weight_change_and_rolls_back(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(872)
            net = Body().double()
            x = torch.randn(4, 5, 5, dtype=torch.double)
            scale = torch.rand(2, 10, dtype=torch.double) + 0.5
        old = net(x)
        with patch.object(
            a.x, "forward", side_effect=lambda body, inputs: body(inputs)
        ):
            virtual = a.intervention(net, x, scale)
            self.assertTrue(torch.equal(net(x), old))
            self.assertRaises(ValueError, a.intervention, net, x, scale[:1])
            self.assertTrue(torch.equal(net(x), old))
        for layer, gain in zip(net.layers, scale, strict=True):
            layer.mlp.up_proj.weight.mul_(gain[:, None])
        self.assertTrue(torch.allclose(net(x), virtual, rtol=1e-6, atol=1e-7))
        self.assertFalse(torch.allclose(old, virtual))

    def test_standalone_followups(self):
        tasks = list(campaign.plan())
        self.assertEqual(len(tasks), len({j.marker for j in tasks}))
        selection = a.job()
        self.assertEqual(tasks.count(selection), 1)
        self.assertEqual(selection.requires, (a.j.DONE,))
        for panel in capacity_live.PANELS:
            jobs = list(capacity_live.jobs(panel, a.m.AMPLITUDE))
            self.assertEqual(len(jobs), 3)
            for check in jobs:
                self.assertIn(a.DONE, check.requires)
                self.assertGreater(tasks.index(check), tasks.index(selection))
