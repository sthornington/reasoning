"""Check floating point intervals against known common factors and direct errors."""

import unittest

import numpy as np

import channel_rounding as a


class Rounding(unittest.TestCase):
    def test_all_legal_values_remain_in_their_intervals(self):
        gen = np.random.default_rng(145)
        old = (gen.uniform(-0.01, 0.01, (1000, 24))).astype("f2")
        old[:5] = 0
        old[5:8, 1] = np.float16(2**-24)
        gains = gen.uniform(0.5, 1.5, len(old)).astype("f4")
        gains[9:11] = [0.5, 1.5]
        new = (old.astype("f4") * gains[:, None]).astype("f2")
        lo, hi = a.intervals(old, new)
        self.assertTrue((lo <= gains).all())
        self.assertTrue((gains <= hi).all())
        self.assertTrue((hi[10:] - lo[10:] < 0.002).all())
        self.assertTrue((hi[:5] - lo[:5] == 1).all())

    def test_corrupt_scales_are_rejected(self):
        old = np.ones((2, 2), dtype="f2")
        for value in (0.8, 1.4, np.inf, np.nan):
            new = old.copy()
            new[0, 0] = value
            self.assertRaises(ValueError, a.intervals, old, new)
        new = old.copy()
        old[1, 0] = 0
        self.assertRaises(ValueError, a.intervals, old, new)

    def test_quadratic_bounds_include_actual_distortion(self):
        old = np.array([[0, 0], [1, 0], [1, 2], [0, 1]], "f4")
        new = np.array([[0, 1], [0.9, 1], [1.3, 2.1], [0, 1.8]], "f4")
        low = np.full(4, 0.95)
        high = np.full(4, 1.25)
        x, y, norm = a.bounds(old, new, low, high)
        self.assertAlmostEqual(norm, float((new.astype("f8") ** 2).sum()))
        matrix = np.linspace(low, high, 3001)[:, :, None] * old[None] - new[None]
        errors = (matrix**2).sum(-1)
        self.assertAlmostEqual(x, errors.min(0).sum(), places=7)
        self.assertAlmostEqual(y, errors.max(0).sum(), places=7)
        self.assertRaises(ValueError, a.bounds, old, new, high, low)
