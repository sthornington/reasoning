"""Test the paired comparisons across two teachers and two seeds."""

import unittest

from teacher_report import repeated_changes


class TestRepeatedChanges(unittest.TestCase):
    def test_identity_direction_and_ties(self):
        cases = (
            (0, 1, 0, 1),
            (1, 0, 1, 0),
            (1, 0, 0, 1),
            (0, 1, 1, 0),
            (1, 1, 1, 0),
            (0, 1, 1, 1),
            (1, 1, 0, 0),
        )
        a, b, c, d = [dict(enumerate(x)) for x in zip(*cases, strict=True)]
        matched = [(7, a, b), (8, c, d)]
        self.assertEqual(repeated_changes(matched, reversed(a)), (7, 1, 1, 2, 2, 1))
        self.assertEqual(repeated_changes(matched, [0, 6]), (2, 1, 0, 0, 0, 1))
        self.assertRaises(ValueError, repeated_changes, matched, [0, 0])
        self.assertRaises(ValueError, repeated_changes, [matched[0]] * 2, a)
        del d[3]
        self.assertRaises(ValueError, repeated_changes, matched, a)
