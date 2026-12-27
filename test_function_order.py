import unittest

import torch

import function_order as f


class FunctionalSort(unittest.TestCase):
    def test_tied_channels_disjoint_and_deterministic(self):
        a = [10, 9, 1, 0, 0, 0, 0, 0]
        b = [10, 2, 7, 5, 0, 0, 0, 0]
        order = f.organize(a, b, 2)
        self.assertEqual(order, [0, 1, 2, 3, 4, 5, 6, 7])
        subsets = f.selections([order], 2)
        self.assertEqual(subsets, f.selections([order], 2))
        self.assertEqual(subsets["tail"], [[6, 7]])
        self.assertRaises(ValueError, f.selections, [[1, 2, 1]], 1)
        self.assertRaises(ValueError, f.organize, a, b, 3)
        self.assertRaises(ValueError, f.organize, a, [float("nan")] * len(b), 2)

    def test_pairs_and_controls(self):
        a, b = f.maps()
        self.assertTrue(
            {q.prefix for x in a for q in x}.isdisjoint(q.prefix for x in b for q in x)
        )
        scores = torch.tensor(
            [[5.0, 1.0, 0.0], [2.0, 4.0, 0.0], [1.0, 0.0, 7.0], [1.0, 0.0, 7.0]]
        )
        y = torch.tensor([0, 1, 2, 2])
        late, early = f.margins(scores, y)
        self.assertEqual(late.item(), 3)
        self.assertEqual(early.item(), 0)
        self.assertRaises(ValueError, f.margins, scores, y.roll(1))
        x = torch.zeros(4, max(f.f.FACT + f.f.WEB) + 1)
        x[[1, 2], f.f.FACT[0]] = 4.0
        self.assertTrue(torch.equal(f.margins(x, None), f.f.interaction(f.f.odds(x))))

    def test_mixed_lengths_and_gates(self):
        x = torch.arange(4 * 3 * 5).view(4, 3, 5).float()
        ends = torch.tensor([0, 2, 1, 0])
        keep = torch.tensor([0, 2])
        changed = f.exchange(x, ends, keep=keep)
        gate = torch.zeros(5, requires_grad=True)
        out = f.exchange(x, ends, gate=gate)
        self.assertTrue(torch.equal(x, out))
        grad = torch.autograd.grad(out[0, 0].sum(), gate)[0]
        self.assertTrue(torch.equal(grad, x[1, 2] - x[0, 0]))
        gate = gate.detach()
        gate[keep] = 1.0
        self.assertTrue(torch.equal(f.exchange(x, ends, gate=gate), changed))
        self.assertTrue(torch.equal(f.exchange(changed, ends, keep=keep), x))
        self.assertTrue(torch.equal(changed[3, 0, keep], x[2, 1, keep]))
        self.assertTrue(torch.equal(changed[1, 0], x[1, 0]))
        self.assertRaises(ValueError, f.exchange, x, ends, gate=gate, keep=keep)

    def test_preferences_count_whole_maps(self):
        z = {"card": [5, 1], "control": [3, 5], "late": [2, 2, 5], "early": [1, 0, 1]}
        b = {"card": [3, 2], "control": [0, 5], "late": [1, 1, 1], "early": [0, 0, 1]}
        trials = {"card": {"swap": z}, "rule": {"swap": b}}
        self.assertEqual(f.preferences(trials), ([-2, 1], [1, 1], [5 / 3]))

    def test_same_total_different_wins(self):
        self.assertEqual(f.comparison({"t": {1, 2}}, {"t": {1, 3}}), {"t": [1, 1, 1]})
        self.assertEqual(f.job().marker, f.DONE)
