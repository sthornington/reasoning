from types import SimpleNamespace
from unittest import TestCase, mock

import dense_contrast as d


class Contrast(TestCase):
    def test_applies_conservative_gate(self):
        self.assertTrue(d.passes(0.2, -0.1, 0.3))
        self.assertFalse(d.passes(0, -2, 0))
        self.assertFalse(d.passes(1, 0.75, 1))
        self.assertFalse(d.passes(1, 0.4, 1.7))
        self.assertFalse(d.passes(1, 0, 0))

    def test_uses_only_shared_prefix(self):
        group = [([x + 4], [7, 9, x + 10, 2]) for x in range(4)]
        self.assertEqual(
            d.pairs(group, "puzzles"), [(0, 2, 1, 2, 10, 11), (2, 2, 3, 2, 12, 13)]
        )
        group[1] = (group[1][0], group[0][1])
        with self.assertRaises(ValueError):
            d.pairs(group, "puzzles")

    def test_real_swap_in_frozen_network(self):
        import torch

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [torch.nn.Identity() for _ in range(d.SITE + 1)]
                )

            def forward(self, input_ids, use_cache):
                h = torch.nn.functional.one_hot(input_ids, 5).float()
                for layer in self.layers:
                    h = layer(h)
                return SimpleNamespace(last_hidden_state=h)

        net = Net()
        model = SimpleNamespace(model=net, lm_head=torch.nn.Identity())
        engine = SimpleNamespace(model=model)
        tokens = torch.tensor([[0, 4], [4, 1], [2, 0], [3, 1]])
        idx = torch.tensor([[0, 0, 1, 1, 0, 1], [2, 0, 3, 0, 2, 3]]).T
        base, h, grad = d.predict(engine, tokens, idx, grad=True)
        axis, control = d.axes(grad, idx, torch.Generator().manual_seed(5))
        delta = ((h[idx[0]] - h[idx[2]]) * axis).sum(-1, keepdim=True)
        edit = axis * delta
        changed = d.move(net(tokens, False).last_hidden_state, idx, edit)
        self.assertTrue(torch.allclose(changed[0, 0], h[1], atol=1e-6))
        self.assertTrue(
            torch.equal(changed[0, 1], net(tokens, False).last_hidden_state[0, 1])
        )
        swap = d.predict(engine, tokens, idx, edit)
        other = d.predict(engine, tokens, idx, control * delta)
        self.assertTrue(torch.allclose(base, -swap))
        self.assertTrue(torch.allclose(base, other))
        self.assertTrue(d.passes(base, swap, other).all())
        self.assertTrue(torch.equal(base, d.predict(engine, tokens, idx)))
        self.assertFalse(net.layers[-1]._forward_hooks)

    def test_truncates_every_response_before_decision(self):
        import torch

        group = [([x], [1, 2]) for x in range(12)]
        for i, j in d.PAIRS:
            group[j] = ([j], [3, 2])
        with mock.patch.object(d.q, "pack", side_effect=RuntimeError) as pack:
            with self.assertRaises(RuntimeError):
                d.probe(None, group, "tools", torch.Generator())
            pack.assert_called_once_with(None, [(x, y[:1]) for x, y in group])

    def test_missing_scores_rejected(self):
        d.validate([[[1.0] * 4] * 8] * 38)
        with self.assertRaises(ValueError):
            d.validate([[[1.0] * 4] * 7] * 38)
