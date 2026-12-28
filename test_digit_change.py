"""Test response classification and the within-panel control."""

import unittest

import digit_change as c


class TestChange(unittest.TestCase):
    def test_shift(self):
        y = ["39", "40"]
        values = [
            y,
            ["+39", "040"],
            ["22", "23"],
            ["23", "22"],
            ["0", "0"],
            ["1", "7"],
            ["", "40"],
        ]
        self.assertEqual(tuple(c.classify(x, y) for x in values), c.KINDS)
        self.assertIsNone(c.integer("3.0"))
        self.assertIsNone(c.integer("1 2"))
        self.assertEqual(c.integer(" -2 "), -2)
        self.assertIsNone(c.integer("no answer"))

    def test_expected(self):
        self.assertEqual(c.expected(["1", "2", "3", "4"]), 0)
        self.assertEqual(c.expected(["2", "9", "8", "3"]), 2)
        self.assertEqual(c.expected(["1", "2", "1", "2", "", ""]), 1)
        self.assertRaises(ValueError, c.expected, ["1", "2"])

    def test_panel(self):
        qs = c.v.d.c.prompts()[400:] + c.v.other.panel()[400:]
        gold = [a for _, _, a in qs]
        for counts, expected in c.summarize(qs, gold):
            self.assertEqual(counts, {"exact": 200})
            self.assertLess(expected, 200)
        self.assertRaises(ValueError, c.check_pair, qs[:2], "+")
        self.assertRaises(ValueError, c.check_pair, [qs[0], qs[0]], "-")
        bad = [(qs[0][0], qs[0][1], "123456"), qs[1]]
        self.assertRaises(ValueError, c.check_pair, bad, "-")
