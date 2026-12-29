"""Compare exact teacher-correct problem pairs rather than marginal totals."""

import unittest

import rule_persistence as p


class RulePersistence(unittest.TestCase):
    def test_classification_is_exclusive(self):
        names = set("abcd")
        examples = ["ab", "aa", "bb", "cc", "ba", "bd", "a!"]
        for guess, label in zip(examples, p.OUTCOMES, strict=True):
            self.assertEqual(p.outcome(*guess, ("a", "b"), names), label)

    def test_teacher_condition_and_turnover(self):
        teacher = ["right", "changed", "right", "right", "right"]
        before = ["right", "right", "three", "neutral", "right"]
        after = ["right", "right", "right", "invalid", "changed"]
        n, counts, transitions = p.summary(teacher, before, after)
        self.assertEqual(n, 4)
        self.assertEqual(counts, [[2, 0, 1, 1, 0, 0, 0], [2, 0, 0, 0, 0, 1, 1]])
        self.assertEqual(transitions, [1, 1, 1])
        self.assertEqual(p.lost_pairs(teacher, before, after), [0, 0, 0, 0, 1, 0])
        self.assertRaises(ValueError, p.summary, teacher, after[:-1], before)

    def test_matching_requires_full_instruction_pair(self):
        self.assertRaises(ValueError, p.classify, [{}], [object()])
        self.assertRaises(ValueError, p.classify, [{}, {}], [])
