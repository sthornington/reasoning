import unittest
from types import SimpleNamespace as NS

import dense_opening_cross as x


class OpeningCross(unittest.TestCase):
    def test_permutation_and_prerequisites(self):
        qs = [NS(domain=i % 7) for i in range(224)]
        indices = x.shift(x.groups(qs))
        self.assertEqual(sorted(indices), list(range(224)))
        self.assertTrue(
            all(qs[j].domain != qs[i].domain for i, j in enumerate(indices))
        )
        with self.assertRaises(ValueError):
            x.groups(qs[:-1])
        self.assertIn(x.scope.DONE, x.job().requires)

    def test_only_intervened_rows(self):
        import torch

        rng = torch.Generator().manual_seed(152)
        h = torch.randn(16, 12, 4, generator=rng)
        untouched = h.clone()
        pos = torch.arange(16), torch.randint(0, 12, (16,), generator=rng)
        v = torch.randn(16, generator=rng)
        y = x.substitute(h, pos, v)
        self.assertTrue(torch.equal(h, untouched))
        self.assertTrue(torch.equal(y[pos[0], pos[1], -1], v))
        self.assertEqual((h != y).count_nonzero(), 16)
        with self.assertRaises(ValueError):
            x.substitute(h, pos, v[:-1])
