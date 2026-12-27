"""CPU tests for exact reparameterization, context transplantation and refusal scoring."""

import unittest
from types import SimpleNamespace

import torch

from activation_map import DONORS
from basis_trial import change_basis, reflector, rotations
from origin_probe import transplant
from refusal_probe import classify, items


class BasisTests(unittest.TestCase):
    def test_equivalence(self):
        torch.manual_seed(27369)
        attn = SimpleNamespace(
            v_proj=torch.nn.Linear(7, 8, bias=False),
            o_proj=torch.nn.Linear(16, 7, bias=False),
        )
        x = torch.randn(4, 3, 7)
        att = torch.randn(4, 4, 3, 3).softmax(-1)

        def output():
            v = attn.v_proj(x).reshape(4, 3, 2, 4).repeat_interleave(2, dim=2)
            mix = (att @ v.transpose(1, 2)).transpose(1, 2).flatten(2)
            return attn.o_proj(mix)

        original = output()
        u = torch.randn(4)
        r = reflector(u)
        self.assertTrue(torch.allclose(r.T @ r, torch.eye(4), atol=1e-6))
        with change_basis(attn, 3, 4, 2, r):
            self.assertTrue(torch.allclose(output(), original, atol=1e-6))
        self.assertTrue(torch.equal(output(), original))

    def test_concentration(self):
        x = torch.tensor([[1.0, -1.0, 1.0, -1.0], [2.0, -2.0, 2.0, -2.0]])
        result = rotations(x)
        r, k = result["aligned"]
        self.assertTrue(torch.allclose((x @ r[:, k]).square().sum(), x.square().sum()))
        self.assertEqual(result["original"][1], 0)

    def test_context_transplant(self):
        batch = {"donor": torch.tensor(DONORS)}
        x = torch.tensor([3.0, 5.0, 4.0, 9.0, 2.0, 3.0]).reshape(6, 1, 1)
        self.assertEqual(transplant(x, batch, 0).flatten().tolist()[:2], [5.0, 3.0])
        self.assertEqual(transplant(x, batch, 2).flatten().tolist()[:2], [8.0, 0.0])
        self.assertEqual(transplant(x, batch, 4).flatten().tolist()[:2], [4.0, 4.0])

    def test_wording(self):
        rows = list(items())
        self.assertEqual(len(rows), 120)
        self.assertEqual(len({q for _, _, q, _ in rows}), 120)
        for j in range(0, 120, 5):
            _, _, neutral, gold = rows[j]
            _, _, ambiguous, other = rows[j + 1]
            self.assertEqual(gold, other)
            self.assertEqual(neutral.splitlines()[1:], ambiguous.splitlines()[1:])
        self.assertEqual(classify("UNKNOWN", True, "SEARCH Ab"), "premature abstention")
        self.assertEqual(classify("UNKNOWN", True, "UNKNOWN"), "correct")
        self.assertEqual(classify("I cannot answer", True, "A 567"), "review")
        self.assertEqual(classify("B 765 9463", True, "B 765"), "private tag output")
        self.assertEqual(classify("A 567", False, "A 567"), "truncated")
