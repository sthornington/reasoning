import unittest
from types import SimpleNamespace

import numpy as np
import torch

import second_width as s


class SecondWidth(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(
            s.degrees({"parameters": 2692905984, "bytes": 1572387744}),
            {"parameters": 2079489024, "bytes": 1254497184},
        )
        self.assertEqual(s.WIDTH, 3584)
        self.assertEqual(len(list(s.jobs())), 12)
        self.assertRaises(ValueError, s.path, "gain-before")
        # There is no padding after the first reduction.
        mat = np.diag([1.0, 9.0, 3.0, 7.0, 16.0])
        self.assertEqual(s.b.choose(mat, 2, padded=False), [0, 2])
        self.assertEqual(s.b.choose(mat, 2), [0, 4])

    def test_gated_gradient_and_energy(self):
        block = torch.nn.Identity()
        layer = SimpleNamespace(mlp=SimpleNamespace(down_proj=block))
        x = torch.ones(2, 3, s.b.WIDTH)
        x[1, 1:] *= 3
        valid = torch.tensor([[True, True, True], [True, False, False]])
        with s.gates([layer], 2, valid) as (params, energy):
            y = block(x)
            self.assertTrue(torch.equal(y, x))
            self.assertTrue(torch.equal(energy[0], torch.ones(2, s.COUNT)))
            grad = torch.autograd.grad((y * valid[:, :, None]).sum(), params)[0]
            self.assertTrue(
                torch.equal(grad[:, 0], torch.tensor([3.0, 1.0]) * s.b.BLOCK)
            )
        self.assertFalse(block._forward_pre_hooks)
        with self.assertRaises(RuntimeError), s.gates([layer], 2, valid):
            raise RuntimeError("abort")
        self.assertFalse(block._forward_pre_hooks)

    def test_position_average(self):
        x = torch.tensor([[3.0, 1.0], [2.0, 3.0], [5.0, 1.0]])
        labels = torch.tensor([0, 1, 0])
        rows = torch.tensor([0, 0, 1])
        self.assertEqual(float(s.margins(x, labels, rows, 2)), 5.5)

    def test_selection_ignore_held_out(self):
        rng = np.random.default_rng(8137)

        def pair(n):
            x = rng.standard_normal((n, s.b.f.N, s.COUNT))
            return x, np.broadcast_to(np.arange(s.COUNT), x.shape)

        train = pair(144)
        a = s.rank(train, pair(72))
        b = s.rank(train, pair(72))
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            for k in s.RAW:
                self.assertEqual(x[k]["drop"], y[k]["drop"])
                self.assertEqual(len(x[k]["drop"]), s.REMOVE)
            self.assertEqual(x["slim-power"]["drop"], list(range(s.REMOVE)))
        ids = s.gather(a, "slim-power", "cpu")
        self.assertEqual(len(ids), 26)
        self.assertTrue(torch.equal(ids[1], torch.arange(10 * 256, 24 * 256)))
        self.assertRaises(ValueError, s.rank, pair(144), pair(32))
