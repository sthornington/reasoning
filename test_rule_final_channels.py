"""Deterministic tests for constant-width exchanges and grouped decision scores."""

import unittest
from unittest.mock import patch

import rule_final_channels as s


class FinalChannels(unittest.TestCase):
    def test_mask_indices_and_padding(self):
        import numpy as np

        old = [12, 15, *range(17, 33)]
        pool = s.masks(old)
        self.assertEqual(len(pool), s.pool_size(old))
        self.assertEqual(len(pool), 323936)
        self.assertTrue((pool.sum(1) == 15).all())
        self.assertFalse(pool[:, -1].any())
        for i in [0, 1, 255, 256, 500, 14535, 14536, len(pool) - 1]:
            self.assertEqual(s.removal(old, i), np.flatnonzero(pool[i] == 0).tolist())
        self.assertRaises(ValueError, s.removal, old, len(pool))
        self.assertRaises(ValueError, s.masks, old[:-1])

    def test_exact_tie_and_group_priority(self):
        import torch

        rows = torch.full((6, 48), -1.0)
        rows[0, ::2] = 1
        rows[1, :4] = 1
        rows[2, ::4] = rows[2, 1::4] = 1
        rows[3, :6] = 1
        rows[4:, :6] = 2
        rows[4:, 6:] = -0.5
        expected = [4, 5, 3, 1, 2, 0]
        self.assertEqual(s.leading(rows, 6).tolist(), expected)
        exact = {
            str(i): [[0.0, v, v > 0] for v in values.tolist()]
            for i, values in enumerate(rows)
        }
        self.assertEqual(s.winner(exact, [5, 4, 3, 1, 2]), 4)
        self.assertEqual(s.winner(exact, [1, 2]), 1)
        self.assertRaises(ValueError, s.leading, rows[:, :47], 3)

    def test_screen_equals_independent_projection_with_factorized_adapter(self):
        from types import SimpleNamespace

        import torch
        import torch.nn.functional as F
        from torch import nn

        g = torch.Generator().manual_seed(19)

        def draw(*size):
            return torch.randn(size, generator=g) * 0.19

        skip, x = draw(4, 5), draw(4, 5)
        wide = draw(12, 5), draw(12, 5), draw(5, 12)
        weights = draw(2, 12), draw(5, 2)
        head = nn.Linear(5, 57446, bias=False)

        class Norm(nn.Module):
            variance_epsilon = 1e-5
            weight = draw(5)

            def forward(self, x):
                return (
                    x
                    * torch.rsqrt(
                        x.square().mean(1, keepdim=True) + self.variance_epsilon
                    )
                    * self.weight
                )

        body = SimpleNamespace(norm=Norm())
        gold = torch.tensor([s.m.c.FACT, s.m.c.WEB] * 2)
        z = head(body.norm(skip))
        with patch.object(s, "TOTAL", 6), patch.object(s, "BLOCK", 2):
            bias, terms = s.estimate(skip, x, z, gold, wide, weights, body, head)
        # The final four competitors include the other tool and both verdict tokens.
        trial = s.b.slice_layer(wide, weights, [1, 4, 5], 2)
        residual = skip + s.q.full_output(x, *trial)
        scale = (
            (skip + s.q.full_output(x, wide, weights))
            .square()
            .mean(1, keepdim=True)
            .add(body.norm.variance_epsilon)
            .rsqrt()
        )
        direct = F.linear(residual * scale * body.norm.weight, head.weight)
        delta = direct[torch.arange(4), gold] - direct[torch.arange(4), gold.flip(0)]
        actual = bias + terms[:, :, [0, 2, 3]].sum(-1)
        torch.testing.assert_close(actual[:, -4], delta)
        torch.testing.assert_close(actual[:, -3], delta)
        torch.testing.assert_close(
            actual[:, -1], direct[torch.arange(4), gold] - direct[:, 14089]
        )


if __name__ == "__main__":
    unittest.main()
