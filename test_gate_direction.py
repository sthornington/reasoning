"""Check matched evidence contrasts, complementary swaps and weight rollback."""

import unittest

import gate_direction as d


class Direction(unittest.TestCase):
    def test_fresh_names(self):
        for name in d.g.PANELS:
            self.assertEqual(len(set(d.prompts(name))), 24)
            self.assertFalse(set(d.prompts(name)) & set(d.g.prompts(name)))
        self.assertRaises(ValueError, d.g.prompts, "A first", aliases=d.g.NAMES)

    def test_balanced_axes(self):
        import torch

        x = torch.zeros(6, 4, 3)
        x[:, :, 0] = 12
        signs = torch.tensor([1, -1, -1, 1])
        x[:, :, 1] = signs
        x[:, :, 2] = torch.tensor([1, -1, -1, 1, 1, -1])[:, None] * signs
        dirs = d.axes(x.reshape(24, 3))
        torch.testing.assert_close(dirs["matched"], torch.tensor([0.0, 1.0, 0.0]))
        torch.testing.assert_close(dirs["control"], torch.tensor([0.0, 0.0, 1.0]))
        self.assertRaises(ValueError, d.axes, torch.zeros(24, 10))

    def test_exchange_decomposition_and_cleanup(self):
        import torch

        x = torch.arange(24 * 5 * 3).reshape(24, 5, 3).float()
        axis = torch.tensor([0.0, 0.6, 0.8])
        module = torch.nn.Identity()
        ends = torch.arange(24) % 5
        rows = torch.arange(24)
        values = x[rows, ends]
        with d.projected(module, ends, axis, False):
            y = module(x)
        with d.projected(module, ends, axis, True):
            other = module(x)
        torch.testing.assert_close(
            y[rows, ends] + other[rows, ends] - values, values[rows ^ 1]
        )
        torch.testing.assert_close(y[rows, (ends + 1) % 5], x[rows, (ends + 1) % 5])
        self.assertTrue(torch.equal(module(x), x))
        self.assertFalse(module._forward_pre_hooks)

    def test_weights_implement_projection(self):
        import torch

        axis = torch.tensor([0.0, 0.6, 0.8])
        x = torch.randn(11, 3)
        params = [torch.randn(n, 3) for n in (9, 2)]
        original = [v.clone() for v in params]
        for sign in (-1, 1):
            shifted = x + sign * (x @ axis)[:, None] * axis
            with d.weight_change(params, axis, sign):
                for a, b in zip(params, original, strict=True):
                    torch.testing.assert_close(x @ a.T, shifted @ b.T)
            self.assertTrue(
                all(torch.equal(a, b) for a, b in zip(params, original, strict=True))
            )
        with (
            self.assertRaises(ValueError),
            d.weight_change([params[0], torch.zeros(1, 3)], axis, 1),
        ):
            self.fail("No change to the second weight")
        self.assertTrue(torch.equal(params[0], original[0]))
