import unittest

import torch

from conditional_width import ARMS, choose, gains


class ConditionalTests(unittest.TestCase):
    def test_interaction_distinguishes_joint_from_interchangeable(self):
        from block_interaction import interaction

        groups = {"a": 0, "b": 0, "c": 1, "d": 1}
        base = dict.fromkeys(groups, 0)
        other = {**base, "b": 1, "c": 1}
        full = dict.fromkeys(groups, 1)
        result = interaction([base, other, other, full], groups)
        self.assertEqual(result, (2, 2, 0.0, 0.0, 0.0))
        self.assertEqual(interaction([base, base, base, full], groups), (4, 0, 1, 1, 1))
        with self.assertRaises(ValueError):
            interaction([base, base, other, {"x": 1}], groups)

    def test_marginal_benefit_matches_an_independent_refit(self):
        generator = torch.Generator().manual_seed(1278)
        x = torch.randn(29, 14, dtype=torch.double, generator=generator)
        x[:, 8] = x[:, 2]
        x[:, 1] = 0
        w = torch.randn(9, 14, dtype=torch.double, generator=generator)
        a = torch.tensor([0, 2, 3, 6, 7])
        b = torch.tensor([1, 4, 5, 8, 9, 10, 11, 12, 13])
        gram = x.T @ x
        actual = gains(w, gram, a, b, 0.03)
        energy = x.square().sum(0)
        scale = 0.03 * energy.clamp_min(0.01 * energy.mean()) + 1e-10
        data = torch.cat([x, torch.diag(scale.sqrt())])
        y = data @ w.T

        def error(kept):
            design = data[:, kept]
            fit = torch.linalg.lstsq(design, y).solution
            return (y - design @ fit).square().sum()

        baseline = error(a)
        expected = torch.stack([baseline - error(torch.cat([a, i.view(1)])) for i in b])
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(gram, x.T @ x)
        with self.assertRaises(ValueError):
            gains(w, gram, a, b[:-1], 0.03)

    def test_same_anchors_budget_and_repeatability(self):
        generator = torch.Generator().manual_seed(47)
        x = torch.randn(66, 32, generator=generator)
        gram = x.T @ x
        w = torch.randn(11, 32, generator=generator)
        anchors = (w.square().sum(0) * gram.diagonal()).topk(12).indices
        selections = []
        for arm in ARMS:
            args = (w, gram, 16, 0.03, arm, 193)
            selected = choose(*args)
            self.assertTrue(torch.equal(selected, choose(*args)))
            self.assertEqual(selected.unique().numel(), 16)
            self.assertTrue(torch.isin(anchors, selected).all())
            selections.append(selected)
        self.assertFalse(torch.equal(*selections))

    def test_localized_effect_survives_weight_exchange_and_rollback(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import conditional_swap as swap

        def network(amplitude):
            blocks = []
            for i in range(26):
                linear = torch.nn.Linear(1, 1, bias=False)
                linear.weight.data.fill_((i + 1) * amplitude)
                blocks.append(SimpleNamespace(mlp=linear))
            return SimpleNamespace(tok=None, blocks=blocks)

        def response(net, inputs):
            return sum(b.mlp(torch.tensor([[1.0], [0.25]])).T for b in net.blocks)

        a, b = network(0), network(1)
        before = [x.mlp for x in a.blocks + b.blocks]
        with patch.multiple(
            swap,
            layers_of=lambda net: net.blocks,
            batches=lambda tok, split: [],
            forward=response,
        ):
            data = swap.inspect(a, b, swap.SEEDS[0])
        self.assertEqual(data["selected"]["top"], list(range(25, 19, -1)))
        self.assertEqual(data["selected"]["rest"], list(range(20)))
        self.assertEqual(
            data["groups"]["top"]["insert"], data["groups"]["top"]["remove"]
        )
        self.assertEqual(
            data["groups"]["top"]["insert"][0] + data["groups"]["rest"]["insert"][0],
            data["gap"][0],
        )
        self.assertEqual(before, [x.mlp for x in a.blocks + b.blocks])
        self.assertTrue(all(not x._forward_hooks for x in before))
