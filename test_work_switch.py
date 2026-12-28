"""Fixed-shape intervention, selection and rollback for the lookup switch."""

import unittest
from types import SimpleNamespace

import torch

import work_switch as s


class Suppression(unittest.TestCase):
    def test_layer_input_and_recovery(self):
        layers = [
            SimpleNamespace(mlp=SimpleNamespace(down_proj=torch.nn.Identity()))
            for _ in range(3)
        ]

        def run(i):
            return layers[i].mlp.down_proj(x)

        x = torch.arange(18).reshape(1, 3, 6)
        ids = [torch.tensor([1, 2]), torch.tensor([3]), torch.tensor([2, 4])]
        with (
            self.assertRaisesRegex(RuntimeError, "simulated"),
            s.silence(layers, ids, [1]),
        ):
            self.assertTrue(torch.equal(run(1), x))
            self.assertFalse(run(0)[:, :, ids[0]].count_nonzero())
            self.assertFalse(run(2)[:, :, ids[2]].count_nonzero())
            self.assertTrue(torch.equal(run(0)[:, :, -1], x[:, :, -1]))
            raise RuntimeError("simulated")
        for i in range(3):
            self.assertTrue(torch.equal(run(i), x))
        with self.assertRaises(ValueError), s.silence(layers, ids, [2, 2]):
            pass

    def test_training_ranks_and_paired_results(self):
        scores = [[2.0 * i, float(i)] * 24 for i in range(s.N)]
        pick = s.selection(scores)
        self.assertEqual(pick["Preference"], list(range(s.N - 4, s.N)))
        self.assertEqual(pick["Discrimination"], list(range(4)))
        self.assertEqual(pick, s.selection(scores))
        choice = [-1, 1, 1, -1, 0, 1, -1, 0] * 6
        self.assertEqual(
            s.summary({"choice": choice, "gap": [-1.0, 2.0] * 24}),
            ["-1.00", "+2.00", "+3.00", 12, 12, 6],
        )
        self.assertRaises(ValueError, s.selection, scores[1:])

    def test_threshold_reuses_training_values_and_excludes_ties(self):
        train = [-4, -2] * 24
        scores = [-4, -2, -3, -1, 0, 1, -2, -4] * 6
        self.assertEqual(s.threshold(train, scores), ["-3.00", 18, 6, 18, 6])
        self.assertRaises(ValueError, s.threshold, train, scores[:-1])

    def test_exhibit_keeps_comparison_directions_together(self):
        scores = [0, 4, 2, 0] * 12
        self.assertEqual(
            s.by_exhibit([0] * 48, scores), ["+1.00", 12, "+1.00 to +1.00"]
        )
        self.assertRaises(ValueError, s.by_exhibit, scores[:-4], scores)
