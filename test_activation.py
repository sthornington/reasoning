"""The controls should cancel a pure digit effect, and the weight changes must be reversible."""

import unittest

import torch

from activation_map import DONORS, families, measure, swap
from activation_surgery import scale, select, span


class ActivationTests(unittest.TestCase):
    def test_families(self):
        seen = set()
        for split in ("map", "replicate", "holdout"):
            for group in families(split):
                self.assertEqual(len(group), 6)
                names = group[0]["user"].splitlines()[0]
                self.assertNotIn(names, seen)
                seen.add(names)
                for j in (0, 2, 4):
                    a, b = group[j : j + 2]
                    self.assertEqual(b["a"] - a["a"], 20)
                    self.assertEqual(
                        sum(x != y for x, y in zip(a["user"], b["user"], strict=True)),
                        1,
                    )
                    self.assertEqual(a["gold"] != b["gold"], j == 0)
                    self.assertEqual(a["a"], group[0]["a"])
                    self.assertEqual(DONORS[j], j + 1)
                    self.assertEqual(DONORS[j + 1], j)

    def test_contrast(self):
        signs = torch.tensor([-1, 1])
        scores = torch.tensor(
            [[-1.0, 1.0, 1.0, 1.0, -1.0, -1.0], [1.0, -1.0, -1.0, -1.0, 1.0, 1.0]]
        )
        change = torch.tensor([[1.0, -1.0] * 3, [-1.0, 1.0] * 3])
        self.assertEqual(
            measure(scores, scores + change, signs)["contrast"], [0.0, 0.0]
        )
        result = measure(scores, scores[:, DONORS], signs)
        self.assertEqual(result["contrast"], [2.0, 2.0])
        self.assertEqual(result["flipped"], [2, 2])
        self.assertEqual(result["control_flips"], [0, 0])

    def test_restore(self):
        module = torch.nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            module.weight.copy_(torch.eye(4))
        w = module.weight.detach().clone()
        with self.assertRaises(RuntimeError), scale(module, span(1, 2), 0):
            self.assertFalse(module.weight[:, 2:].any())
            raise RuntimeError("abort")
        self.assertTrue(torch.equal(w, module.weight))
        x = torch.arange(48).float().reshape(2, 6, 4)
        batch = {
            "donor": torch.tensor([1, 0]),
            "source": torch.tensor([2, 2]),
            "last": torch.tensor([5, 5]),
        }
        with swap(module, batch, "digit", span(0, 2)):
            expected = x.clone()
            expected[:, 2, :2] = x.flip(0)[:, 2, :2]
            self.assertTrue(torch.equal(module(x), expected))
        self.assertTrue(torch.equal(module(x), x))
        with swap(module, batch):
            self.assertTrue(torch.equal(module(x), x.flip(0)))
        self.assertTrue(torch.equal(module(x), x))

    def test_selection(self):
        ids = select([3, -5, 0.001, 0.01, 1, -0.1], [2, 3, 1, 2, 1, 3])
        self.assertEqual(ids["peak"], 0)
        self.assertEqual(ids["quiet"], 2)
        self.assertEqual(len(set(ids.values())), 3)
