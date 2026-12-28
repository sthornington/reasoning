"""Check the direction and size of the response separately."""

import unittest

import writer_error as w


class Split(unittest.TestCase):
    def test_orthogonal(self):
        self.assertEqual(w.split([[1], [4], [0]])[:4], (0, 0, 1, 4))
        self.assertEqual(w.split([[4], [1], [2]]), (0.5, 1, 0.25, 0, 0.25))
        with self.assertRaises(ValueError):
            w.split([[2], [0], [0]])

    def test_boost(self):
        actual = [[1] * 64, [1] * 64, [0.6] * 64]
        reverse = [[1] * 64, [0.25] * 64, [0.3] * 64]
        diffs = w.compare(actual, reverse, draws=80)
        for (effect, lo, hi), expected in zip(
            diffs, [0.3, 0, -0.33, 0.48, 0.15], strict=True
        ):
            self.assertAlmostEqual(effect, expected)
            self.assertAlmostEqual(lo, hi)
