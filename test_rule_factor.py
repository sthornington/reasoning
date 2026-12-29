"""Test matched augmented pairs, negative control and factor attribution."""

import unittest
from collections import Counter

import rule_factor as m
import rule_factor_report as report


class Factors(unittest.TestCase):
    def test_labels(self):
        qs = m.r.validate_cases()["train"][:4]
        get = lambda v: (v.uid, v.prompt, v.answer)
        group = list(map(get, qs[:2]))
        rows = m.expand(group)
        self.assertEqual(len(set(rows)), 48)
        for side in (0, 1):
            part = rows[side::2]
            self.assertEqual(
                Counter(v for _, v, _ in part), Counter(w for _, _, w in part)
            )
            for prompt, y, z in part:
                self.assertEqual(m.names.solve(prompt), m.r.NAMES[y])
                self.assertNotEqual(y, z)
                self.assertIn(m.r.NAMES[z], m.names.roles(prompt))
        self.assertRaises(ValueError, m.expand, group[::-1])
        self.assertRaises(ValueError, m.training, [group, list(map(get, qs[2:]))])

    def test_independent_coefficients(self):
        import torch

        old = torch.arange(14 * 7).reshape(14, 7)
        new = 1000 + torch.arange(26 * 7).reshape(26, 7)
        parts = m.cross(old, new)
        self.assertTrue(torch.equal(parts[m.GATE][2:], old[2:]))
        self.assertTrue(torch.equal(parts[m.CLUE][:2], old[:2]))
        self.assertTrue(torch.equal(parts[m.CLUE][2:], parts[m.BOTH][2:]))
        self.assertTrue(torch.equal(parts[m.GATE][:2], parts[m.BOTH][:2]))
        self.assertTrue(torch.equal(parts[m.WRONG][:2], parts[m.BOTH][:2]))
        self.assertTrue(torch.equal(parts[m.WRONG][2:], new[14:]))
        self.assertRaises(ValueError, m.cross, old, new[:25])

    def test_gain_loss_and_family_counts(self):
        first = [True] * 1152
        test = first.copy()
        test[0] = test[1] = test[48] = test[5] = False
        self.assertEqual(
            report.changes(first, test), [574, 0, 2, 574, 0, 2, 573, 285, 0, 2]
        )
        self.assertEqual(
            report.changes(test, first), [576, 2, 0, 576, 2, 0, 576, 288, 2, 0]
        )
        self.assertRaises(ValueError, report.changes, first, test[:-1])

    def test_component_attribution(self):
        old = [False] * 4 + [True] * 4
        combined = [not a for a in old]
        gate = [False, True, False, True, True, False, True, False]
        clue = [False, False, True, True, True, True, False, False]
        self.assertEqual(
            report.components(old, gate, clue, combined, 1), [[1] * 4, [1] * 4]
        )
        self.assertEqual(
            report.components(old, gate, clue, combined, 2),
            [[1, 0, 1, 0], [0, 1, 0, 1]],
        )
        self.assertEqual(
            report.components(old, gate, clue, combined, 4),
            [[1, 0, 0, 0], [0, 0, 0, 1]],
        )
        self.assertRaises(
            ValueError, report.components, old, gate[:-1], clue, combined, 1
        )
        self.assertRaises(ValueError, report.components, old, gate, clue, combined, 3)

    def test_prerequisites(self):
        for k in m.FILES:
            self.assertEqual(m.t.receipt(k), m.DONE)
            self.assertIn(m.DONE, m.names.direct.job(k).requires)
            self.assertIn(m.DONE, m.r.trial(k).requires)
