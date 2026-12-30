import unittest

import dense_partial_geometry as g


class Geometry(unittest.TestCase):
    def test_physical_weights(self):
        import torch

        rng = torch.Generator().manual_seed(291)

        def sample(*shape):
            return torch.randn(*shape, dtype=torch.double, generator=rng)

        params = [(sample(4, 6), sample(8, 4)) for _ in range(4)]
        actual = g.gram(params)
        dense = torch.stack([(2 * b @ a).flatten() for a, b in params])
        torch.testing.assert_close(actual, dense @ dense.T)
        diff = dense[1:] - dense[0]
        torch.testing.assert_close(g.updates(actual.unsqueeze(0))[0], diff @ diff.T)
        # Ignore an equivalent reparameterization of the rank coordinates.
        a, b = params[0]
        rotated = (a.flip(0) * 4, b.flip(1) / 4)
        torch.testing.assert_close(g.gram([rotated, *params[1:]]), actual)

    def test_wrong_agreement(self):
        ok = (True, "a", True)
        wrong = (True, "b", False)
        unfinished = (False, "b", False)
        left = [wrong] * 124 + [ok, wrong, unfinished, ok]
        right = [wrong] * 124 + [ok, ok, wrong, wrong]
        self.assertEqual(
            g.compare((left, right), [True] * 127 + [False]), [125, 1, 0, 1]
        )
        with self.assertRaises(ValueError):
            g.compare((left, right[:100]), [True] * 128)
