import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import channel_rank as c


class ChannelOrder(unittest.TestCase):
    def test_rollback_after_failed_measurement(self):
        original, changed = object(), object()
        swaps = []

        def restore(engine, values):
            swaps.append(values)

        with (
            patch.object(c.base.core, "restore", side_effect=restore),
            patch.object(c.base, "logits", side_effect=[RuntimeError("abort"), {}]),
            self.assertRaisesRegex(RuntimeError, "abort"),
        ):
            c.run_at(None, None, original, {}, changed)
        self.assertEqual(swaps, [changed, original])

    def test_recover_linear_combination(self):
        data = torch.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0], [1.0, 1.0, 5.0]])
        w = torch.tensor([[1.0, 2.0, 4.0]])
        ids = torch.tensor([1, 0])
        gram = data.T @ data
        saved = gram.clone()
        adjusted = c.base.core.recover(w, gram, ids, 0.0)
        self.assertTrue(torch.allclose(data[:, ids] @ adjusted.T, data @ w.T))
        self.assertTrue(torch.equal(gram, saved))

    def test_permutation_and_inverse(self):
        x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        source = [(x, x + 3, x.T * 2)]
        ids = torch.tensor([[3, 0, 2, 4, 5, 1]])
        gate, up, down = c.reorder(source, ids)[0]
        self.assertTrue(torch.equal(gate[0], x[3]))
        self.assertTrue(torch.equal(down[:, 0], 2 * x[3]))
        z = torch.tensor([2.0, 1.0, 0.0, 1.0])
        self.assertTrue(
            torch.equal(
                down @ ((gate @ z) * (up @ z)), source[0][2] @ ((x @ z) * ((x + 3) @ z))
            )
        )
        ids[0, 0] = 0
        self.assertRaises(ValueError, c.reorder, source, ids)

    def test_ranking_and_holdout(self):
        grads = np.array([[[1.0, -3.0, 1.0]], [[2.0, -4.0, 0.0]]])
        power = np.array([[[4.0, 5.0, 9.0]], [[2.0, 1.0, 2.0]]])
        order = c.orders(grads, power)
        self.assertEqual(order["reply"].tolist(), [[1, 0, 2]])
        self.assertEqual(order["energy"].tolist(), [[2, 0, 1]])
        self.assertTrue(np.array_equal(order["draw"], c.orders(grads, power)["draw"]))
        self.assertEqual(c.check_sample(grads, [torch.tensor([0, 1])]), 4.0)
        self.assertRaises(ValueError, c.orders, grads, -power)
        self.assertRaises(ValueError, c.orders, grads, power[:1])

    def test_gram_and_gradient_exclude_padding(self):
        layer = torch.nn.Identity()
        stack = [SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))]
        x = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
        valid = torch.tensor([[True, True], [True, False]])
        gram = torch.zeros(3, 3)
        with c.s.gates(stack, 2, valid, block=1, grams=[gram], width=3) as (g, power):
            out = layer(x)
            grad = torch.autograd.grad(out[valid].sum(), g)[0]
            self.assertTrue(torch.equal(x, out))
            self.assertTrue(torch.equal(power[0][1], x[1, 0].square()))
            self.assertTrue(torch.equal(grad[0], x[0].sum(0)))
            self.assertTrue(torch.equal(grad[1], x[1, 0]))
        self.assertTrue(torch.equal(gram, x[valid].T @ x[valid]))
        self.assertFalse(layer._forward_pre_hooks)
        self.assertEqual(c.job().marker, c.DONE)
