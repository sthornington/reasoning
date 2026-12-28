"""Group-resampling and repeatability checks."""

import random
import unittest

import trade_report as r
import writer_cross as c


class Checks(unittest.TestCase):
    def test_indices(self):
        idx = r.grouped_indices(random.Random(97))
        self.assertEqual(len(idx), 100)
        self.assertTrue(
            all((a ^ 1) == b for a, b in zip(idx[::2], idx[1::2], strict=True))
        )
        self.assertEqual(idx[32:64], [v + 32 for v in idx[:32]])
        self.assertEqual(idx[76:88], [v + 12 for v in idx[64:76]])
        self.assertEqual(idx[88:], [v + 24 for v in idx[64:76]])
        self.assertEqual(
            r.interval([3] * 100, [2] * 100, draws=80),
            ["+1.00000", "+1.00000 to +1.00000"],
        )

    def test_changes(self):
        a = ([0, 1, 0, 1], [1, 0, 1, 1])
        b = ([0, 1, 1, 1], [1, 0, 0, 0])
        self.assertEqual(c.repeat_changes(a, b), [2, 1, 1, 3, 1, 1, 1])
        self.assertRaises(ValueError, c.repeat_changes, a, ([1], [1]))

    def test_overlap(self):
        import trade_overlap as t

        first = [[0, 0, 1, 3], [0, 1, 0, 3], [0, 3, 1, 2]]
        second = [[0, 0, 1, 3], [0, 1, 1, 3], [0, 2, 0, 3]]
        self.assertEqual(t.proposals(first, second, 24)[:4], (2, 1, 2, 1))
        self.assertEqual(
            t.endpoints([[2, 3, 4]], [[1, 2, 4]], [[0, 2, 4]], 2, 5),
            (1, 1, 0, 0.5, 1, 0.5),
        )
        with self.assertRaises(ValueError):
            t.endpoints([[2, 3, 4]], [[1, 2, 3]], [[0, 2, 4]], 2, 5)
        self.assertEqual(
            t.common({1, 2, 3, 4}, {1, 2}, ({2, 3, 4}, {1, 4}), ({2, 3}, {1, 4})),
            [4, 2, 1, 1, 2, 1, 0],
        )

    def test_opposite(self):
        import trade_overlap as t

        self.assertEqual(
            t.common({1, 2}, {1, 2}, ({2}, {1}), ({1}, {2})), [2, 2, 0, 0, 0, 0, 2]
        )
