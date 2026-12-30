import unittest

import dense_opening_choice as m


class Choice(unittest.TestCase):
    def test_stops_and_costs(self):
        a = [("A", "limit", 11), ("B", "closed", 12), ("C", "limit", 13)]
        b = [("X", "closed", 9), ("Y", "limit", 7), ("Z", "early", 6)]
        self.assertEqual(m.combine(m.COMMON, [a, b]), (["A", "B", "C"], 3, 36))
        self.assertEqual(m.combine(m.OTHER, [a, b]), (["X", "Y", "Z"], 3, 22))
        self.assertEqual(m.combine(m.RETRY, [a, b]), (["X", "B", "C"], 5, 51))
        self.assertEqual(m.combine(m.REVERSE, [a, b]), (["A", "Y", "C"], 6, 58))
        with self.assertRaises(ValueError):
            m.decide(m.RETRY, "unknown", "closed")
        with self.assertRaises(ValueError):
            m.combine(m.RETRY, [a, b[:1]])

    def test_independent_choice_is_only_a_bound(self):
        def cases(items, paired):
            return {
                "answers": set(items),
                "count": set(paired),
                "groups": set(),
                "equivalent": set(),
            }

        a, b = cases([0, 2], []), cases([1], [])
        gold = cases([0, 1, 2, 3], [0, 2])
        rows = m.bounds(gold, a, b, cases([0, 1, 2], [0]))
        self.assertEqual(rows[0], "| answers | 4 | 0 | 2 | 1 | 3 | 3 | 1 |")
        self.assertEqual(rows[1], "| count | 2 | 0 | 0 | 0 | 0 | 1 | 1 |")
        with self.assertRaises(ValueError):
            m.bounds(gold, a, b, gold)
