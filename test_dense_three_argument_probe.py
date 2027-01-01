"""Grouped numerical probes may only use eligible training labels."""

from unittest import TestCase

import dense_three_argument_probe as probe


class DigitReader(TestCase):
    def test_skip_month_zero_and_decimal_point(self):
        self.assertEqual(probe.slot("WEB", 8), -1)
        self.assertEqual(probe.slot("WEB", 9), 0)
        self.assertEqual(probe.slot("NO", 7), -1)
        self.assertEqual(probe.slot("YES", 8), 5)
        self.assertEqual(probe.slot("FACT", 2), -1)

    def test_groups_cannot_teach_their_own_predictions(self):
        import numpy as np

        groups = np.repeat(np.arange(24), 2)
        slots = np.arange(len(groups)) % 2
        z = np.random.default_rng(890).normal(size=(len(groups), 32))
        k = z @ z.T
        digits = (groups + slots) % 10
        ref = probe.predictions(k, groups, slots, digits)
        for use in (groups < 2, groups >= 12):
            changed = digits.copy()
            changed[use] = (changed[use] + 3) % 10
            compare = probe.predictions(k, groups, slots, changed)
            np.testing.assert_array_equal(compare[:, use], ref[:, use])
            if use[24]:
                np.testing.assert_array_equal(compare, ref)
