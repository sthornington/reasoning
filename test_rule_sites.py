"""Test isolation of the exchanged position and the same-answer control."""

import unittest

import torch

import rule_sites as s


class Rules(unittest.TestCase):
    def test_single_position(self):
        values = torch.arange(8 * 7 * 2).view(8, 7, 2)
        original = values.clone()
        pos = (torch.arange(8), torch.tensor([0, 1, 2, 3, 2, 3, 5, 6]))
        for mask in [1, 2, 3]:
            shift = s.exchange(pos, mask)
            y = shift(None, (), values)
            self.assertTrue(torch.equal(values, original))
            self.assertTrue(torch.equal(y[pos], values[pos][torch.arange(8) ^ mask]))
            self.assertEqual((y != values).sum().item(), 16)
            self.assertTrue(torch.equal(shift(None, (), y), original))
        self.assertRaises(ValueError, s.exchange, pos, 0)

    def test_selection_rewards_both_reversals(self):
        def rows(a, b, c, d):
            return [[5 - a] * 4 + [5 - c] * 4, [5 - b] * 4 + [5 - d] * 4, [5] * 8]

        strong = rows(2, 3, 1, 4)
        self.assertEqual(s.effects(strong, "logic"), (2, 3))
        self.assertEqual(s.effects(strong, "riddle"), (1, 4))
        self.assertEqual(s.score(strong), 1.5)
        self.assertEqual(s.score(rows(0, 9, 9, 0)), 0)
        panel = {
            "layers": {"0": rows(0, 9, 9, 0), "1": strong, "2": rows(-2, 1, 2, -3)}
        }
        self.assertEqual(s.select(panel, ((0, 3),)), ([1], [0]))
