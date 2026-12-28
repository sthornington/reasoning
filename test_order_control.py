"""Check adapter size controls, correspondence and queue registration."""

import unittest

import torch

import layer_reserve
import order_control as c
import state_tools


class Controls(unittest.TestCase):
    def test_shortening(self):
        rng = torch.Generator().manual_seed(842)
        a, b = (
            torch.randn(20, 49, generator=rng, dtype=torch.double),
            torch.randn(32, 20, generator=rng, dtype=torch.double),
        )
        (x, y), err = c.shorten(a, b)
        self.assertEqual(x.shape, (8, 49))
        self.assertEqual(y.shape, (32, 8))
        exact = b @ a
        spectrum = torch.linalg.svdvals(exact)
        torch.testing.assert_close((exact - y @ x).norm(), spectrum[8:].norm())
        self.assertAlmostEqual(err, float((exact - y @ x).norm() / exact.norm()))
        self.assertRaises(ValueError, c.shorten, a[:7], b[:, :7])

    def test_target_shift(self):
        rng = torch.Generator().manual_seed(45)
        parent = [
            (torch.randn(8, 45, generator=rng), torch.randn(25, 8, generator=rng))
            for i in range(2)
        ]
        extra = {
            1: (torch.randn(12, 45, generator=rng), torch.randn(25, 12, generator=rng))
        }
        full = c.o.expand(parent, extra, 1.0)
        shifted, short, base, errors = c.modify(parent, full, [1], 1)
        self.assertEqual(set(errors), {"1"})
        self.assertIs(short[0], parent[0])
        self.assertIs(base[0], parent[0])
        self.assertIs(shifted[0], full[0])
        self.assertTrue(shifted[1][0].equal(full[1][0]))
        self.assertTrue(shifted[1][1][:, :8].equal(parent[1][1]))
        self.assertTrue(shifted[1][1][:, 8:].equal(extra[1][1].roll(1, 1)))
        torch.testing.assert_close(base[1][1] @ base[1][0], parent[1][1] @ parent[1][0])
        self.assertRaises(ValueError, c.modify, parent, full, [0], 1)

    def test_control_routing(self):
        for kind in c.f.MODELS:
            self.assertEqual(len(c.arms(kind)), 4)
            self.assertEqual(c.job(kind).requires, (c.o.marker(kind),))
            for k in c.arms(kind):
                self.assertEqual(c.f.receipt(k), c.marker(kind))
                self.assertEqual(
                    state_tools.adapter_files(k), (c.f.model(k), c.f.path(k))
                )
                self.assertEqual(layer_reserve.adapter_base(k), c.f.model(k))
