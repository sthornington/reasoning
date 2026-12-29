from unittest import TestCase

import rule_width_repeat as e


class Repeat(TestCase):
    def test_swaps_pay_for_the_same_channels(self):
        x = [0] * 26
        y = x.copy()
        for i in (5, 11, 17):
            y[i] = 18
        for i in (7, 19, 20):
            x[i] = 18
        layouts = e.designs(x, y, e.m.old.r.a.SITES)
        for k, v in layouts.items():
            self.assertEqual(e.m.different(x, v), list(e.SWAPS[k]))
            self.assertCountEqual(x, v)
        self.assertEqual(e.m.different(layouts["Read"], layouts["Both"]), [17, 20])
        self.assertRaises(ValueError, e.designs, x, y, [5, 17, 20])
        self.assertRaises(ValueError, e.designs, y, x, e.m.old.r.a.SITES)
        y[11] = 9
        self.assertRaises(ValueError, e.designs, x, y, e.m.old.r.a.SITES)

    def test_matched_successes_not_net_totals(self):
        def rows(hits):
            return [(1 if i in hits else -1, i in hits) for i in range(4)]

        self.assertEqual(
            e.changed(rows({0, 2}), rows({1, 2}), rows({0, 1, 3})),
            [4, 2, 2, 1, 1, 3, 1, 2, "+0.000"],
        )
        split = {k: [[1, True] for _ in range(n)] for k, n in e.m.SIZES.items()}
        self.assertEqual(
            [len(v) for v in e.panels(split).values()], [16, 36, 24, 12, 32]
        )
        split["enough"][0] = [-1, False]
        self.assertEqual(sum(v[1] for v in e.panels(split)["Database"]), 35)
