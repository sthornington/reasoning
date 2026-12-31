import unittest

import dense_memory_pair as pair


class LiveMemory(unittest.TestCase):
    def test_selection_and_dependencies(self):
        a, b, c = pair.jobs()
        self.assertIn(a.marker, b.requires)
        self.assertIn(b.marker, c.requires)
        earlier = pair.selected("first")
        self.assertEqual(pair.selected("smoke"), [earlier[0], earlier[2]])
        self.assertEqual(earlier + pair.selected("last"), list(range(0, 768, 2)))

    def test_controls(self):
        yes, no = pair.cases.n.YES, pair.cases.n.NO
        values = [yes, 2, 1, no, -2, -1] * 7 + [2.0e-8]
        data = pair.parse([values], 1)
        self.assertEqual(data["wide"], [(yes, 1), (no, -1)])
        with self.assertRaises(ValueError):
            pair.parse([values[:-1] + [1e-4]], 1)
        values[2] = 4
        with self.assertRaises(ValueError):
            pair.parse([values], 1)

    def test_both_vs_direction(self):
        yes, no = pair.cases.n.YES, pair.cases.n.NO
        tokens = [(yes, 1), (no, -1), (no, -1), (no, -2), (yes, 1), (yes, 1)]
        self.assertEqual(
            pair.effects(tokens, [yes, no, yes, no, yes, yes]), ({0}, {2}, {0, 1})
        )

    def test_distinct_orders(self):
        yes, no = pair.cases.n.YES, pair.cases.n.NO
        first = [yes, 2, 1, no, 1, 4] * 7
        second = [no, -2, 0, no, 2, 4] * 7
        data = pair.orientations([first + second + [1e-8]], 1)
        self.assertEqual(data[0]["both"], [(yes, 1), (no, -3)])
        self.assertEqual(data[1]["both"], [(no, -2), (no, -2)])
        with self.assertRaises(ValueError):
            pair.orientations([first + [1e-8]], 1)

    def test_pass(self):
        pairs = set(range(1, 192, 16))
        scores = {k: (set(), {0}, set()) for k in pair.RULES}
        scores["both"] = (pairs, {0}, set())
        self.assertTrue(pair.passed(scores))
        scores["wrong"] = scores["both"]
        self.assertFalse(pair.passed(scores))
        scores["wrong"] = scores["standard"]
        scores["both"] = (pairs, {1}, set())
        self.assertFalse(pair.passed(scores))
        scores["both"] = (set(range(16)), {0}, set())
        self.assertFalse(pair.passed(scores))
