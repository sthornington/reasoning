import unittest
from unittest.mock import patch

import torch

import route_protect as rp


class ProjectionChecks(unittest.TestCase):
    def test_basis_preservation_and_controls(self):
        rng = torch.Generator().manual_seed(419)
        x = torch.randn(25, 12, generator=rng)
        q = rp.basis(x, 4)
        self.assertTrue(torch.allclose(q.T @ q, torch.eye(4), atol=1e-5))
        control = torch.linalg.qr(torch.randn(12, 4, generator=rng)).Q
        a, b = torch.randn(2, 10, 12, generator=rng)
        updates = {k: rp.modify(a, b, q, control, k) - a for k in rp.ARMS}
        self.assertLess((updates["protect"] @ q).abs().max().item(), 2e-6)
        self.assertLess((updates["random"] @ control).abs().max().item(), 2e-6)
        self.assertGreater((updates["random"] @ q).norm().item(), 0.1)
        self.assertTrue(
            torch.allclose(updates["scale"].norm(), updates["protect"].norm())
        )
        with self.assertRaises(ValueError):
            rp.basis(torch.ones_like(x), 4)
        with self.assertRaises(ValueError):
            rp.capture(None, None, None, "test")

    def test_real_projection_reversible_even_on_error(self):
        def model():
            return [
                (torch.nn.Linear(10, 6, bias=False), torch.nn.Linear(10, 4, bias=False))
            ]

        source, target = model(), model()
        original = [p.weight for p in target[0]]
        x = {0: torch.randn(14, 10)}
        y = {0: torch.randn(15, 10)}
        for k in rp.ARMS:
            with (
                patch.object(rp, "RANK", 4),
                self.assertRaisesRegex(ValueError, "interrupt"),
                rp.changed(source, target, [0], x, y, k) as results,
            ):
                self.assertEqual(len(results), 2)
                self.assertIsNot(target[0][0].weight, original[0])
                raise ValueError("interrupt")
            for module, weight in zip(target[0], original, strict=True):
                self.assertIs(module.weight, weight)
