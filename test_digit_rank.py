"""Check projection algebra and controls without a language model."""

import unittest
from unittest.mock import patch

import digit_rank as d


class TestRank(unittest.TestCase):
    def test_response_spectrum(self):
        import torch

        x = torch.diag(torch.tensor([5.0, 1.0, 2.0]))
        delta = torch.diag(torch.tensor([2.0, 7.0, 4.0]))
        v, energy = d.directions(x, delta, 2)
        torch.testing.assert_close(v @ v.T, torch.diag(torch.tensor([1.0, 0.0, 1.0])))
        self.assertAlmostEqual(energy[0], 100 / 213)
        self.assertAlmostEqual(energy[1], 164 / 213)
        self.assertRaises(ValueError, d.directions, x, 0 * delta, 2)
        self.assertRaises(ValueError, d.directions, x, delta, 4)

    def test_shared_factor_arms_and_complement(self):
        import torch

        rng = torch.Generator().manual_seed(8001)

        def draw(m, n):
            return torch.randn((m, n), generator=rng) * 0.1

        w = draw(32, 16), draw(32, 16), draw(16, 32)
        x, delta, shuffled = draw(30, 16), draw(16, 16), draw(16, 16)
        v, _ = d.directions(x, delta, 16)
        null, _ = d.directions(x, shuffled, 8)
        with patch.object(d, "RANKS", (1, 8, 16)):
            arms = dict(d.variants(w, delta, shuffled, v, null))
        for row in arms.values():
            self.assertIs(row[2], w[2])
        self.assertIs(arms["gate"][1], w[1])
        self.assertIs(arms["up"][0], w[0])
        for j in (0, 1):
            torch.testing.assert_close(arms["matched"][j], arms["r16"][j])
            torch.testing.assert_close(
                arms["r8"][j] + arms["rest"][j] - w[j], arms["matched"][j]
            )
            self.assertFalse(torch.equal(arms["r8"][j], arms["null"][j]))
            self.assertEqual(
                int(torch.linalg.matrix_rank(arms["r8"][j] - w[j], atol=1e-6)), 8
            )
        self.assertRaises(AssertionError, d.low_rank, w, delta, 2 * v)

    def test_missing_control(self):
        sample = {"full": [[100, 50]] * 4, "digits": [[100, 50]] * 4, "nondigits": 0}
        data = {s: dict.fromkeys(d.LABELS, sample) for s in d.SIDES}
        data["energy"] = {k: 0.1 for k in ("r1", "r8", "r32", "r128", "null")}
        d.validate(data, data)
        del data["small"]["null"]
        self.assertRaises(ValueError, d.validate, data, data)
