import unittest

import dense_turn_pairs as p


class Pairs(unittest.TestCase):
    def test_stratified_group_bootstrap(self):
        domains = ("a", "b") * 28
        draws = p.samples(domains)
        self.assertEqual(len(draws), p.DRAWS)
        self.assertTrue(
            all(len(draw) == 56 and sum(i % 2 for i in draw) == 28 for draw in draws)
        )
        with self.assertRaises(ValueError):
            p.samples(domains[:12])

    def test_conditional_scores(self):
        ids = [list(range(56))]
        self.assertEqual(
            p.difference({1, 2, 3}, {0, 1, 4, 5}, {0, 1, 2, 4}, ids),
            [4, 2, 3, 2, 1, "+25.0", "+25.0 to +25.0"],
        )
        self.assertEqual(
            p.difference({0, 1}, {2, 3}, {0, 1, 2, 3}, ids)[-1], "+0.0 to +0.0"
        )
        self.assertEqual(p.difference({1}, {2}, set(), ids)[-2:], ["–", "–"])
        with self.assertRaises(ValueError):
            p.difference({224}, set(), {0}, ids)
