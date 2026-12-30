import unittest

import dense_five_probe as probe
import dense_truth_order as order


class TruthOrder(unittest.TestCase):
    def test_distinct(self):
        keys = list(range(16))
        bits = [k < 4 for k in keys]
        margin = {k: int(bits[k]) for k in keys}
        tables = [(keys, bits)] * 2
        self.assertEqual(order.distinct(tables, {0, 5}, [margin]), (16, 2, 12, 8, 0))
        margin[8] = 1
        self.assertEqual(order.distinct(tables, set(), [margin]), (16, 0, 12, 12, 1))
        with self.assertRaises(ValueError):
            order.distinct([(keys[:15], bits)], set(), [margin])

    def test_bounds(self):
        def limits(lo, hi):
            return [(lo, False), (hi, True)]

        groups = [limits(0, 2), limits(1, 3), limits(2, 4), limits(1, 1)]
        self.assertEqual(order.group_oracle(groups), (3, 2))
        self.assertEqual(order.group_oracle(groups[:3:2]), (2, 1))
        self.assertEqual(order.group_oracle([limits(2, 1)]), (0, 0))
        for bad in ([], [(0, True)], limits(0, float("nan"))):
            with self.assertRaises(ValueError):
                order.interval(bad)

    def test_constant_shift(self):
        table = [(int(i == j) + 1, i == j) for i in range(4) for j in range(4)]
        plain = order.summary([table] * 68, 0)
        fixed = order.summary([table] * 68, -2)
        self.assertEqual(plain, (set(), 17, 17, 0, 816))
        self.assertEqual(fixed, (set(range(17)), *plain[1:]))
        table[0] = (1, True)
        self.assertEqual(order.reversals(table), (3, 12))
        with self.assertRaises(ValueError):
            order.reversals(table[:15])
        with self.assertRaises(ValueError):
            order.summary([table] * 67, 0)

    def test_grouped_folds(self):
        import numpy as np

        folds = probe.split()
        self.assertEqual(sorted(i for group in folds for i in group), list(range(48)))
        targets = np.eye(5)[np.arange(64) % 5]
        scores = np.zeros_like(targets)
        kernel = targets @ targets.T
        stats = probe.screen(kernel, scores, targets, [(0,), (1,)])
        for result in stats["results"].values():
            self.assertEqual(result["delta"], [64, 16, 32, 32])
            self.assertEqual(result["readout"], result["delta"])
        with self.assertRaises(ValueError):
            probe.screen(kernel, scores, targets, [(1,), (1,)])
