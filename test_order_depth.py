"""Check matched layer sets, signed interactions and the six-decision endpoint."""

import unittest

import order_depth as d


class Depth(unittest.TestCase):
    def test_sets_match_exact_mean_and_source(self):
        for n in d.c.DEPTH.values():
            locations = d.groups(n)
            self.assertEqual(
                locations["mapped"], d.c.groups(list(range(n)), n)["mapped"]
            )
            self.assertEqual(len({tuple(x) for x in locations.values()}), 10)
            self.assertEqual(len({sum(x) for x in locations.values()}), 1)
            for x in locations.values():
                self.assertEqual(len(set(x)), 4)
                self.assertTrue(min(x) >= round(0.6 * (n - 1)) and max(x) < n)
        self.assertEqual(len(list(d.jobs())), 3)

    def test_joint_counts_and_signed_interactions(self):
        def panel(x):
            return {k: {"gaps": [x] * 12, "correct": [True] * 12} for k in d.TESTS}

        data = {arm: panel(1) for arm in d.arms()}
        data["original"] = panel(3)
        data["swap-mapped"] = panel(-1)
        s = data["original"]
        s["above"]["correct"][0] = False
        s["below"]["correct"][1] = False
        s["missing"]["correct"][1] = False
        self.assertEqual(d.joint(s), [11, 11, 11, 10])
        self.assertEqual(d.interaction(data), [8, 4, -4])
        d.validate(data)
        data["fit-other0"]["missing"]["gaps"][1] = float("nan")
        self.assertRaises(ValueError, d.validate, data)
        del data["fit-other0"]
        self.assertRaises(ValueError, d.validate, data)
