"""Tests for disjoint rank edits, substitutions and command scoring."""

from itertools import pairwise
from unittest import TestCase

import dense_three_card_report as r

t, e = r.trial, r.edit


class CardSurgery(TestCase):
    def test_join_only_free_ranks(self):
        import numpy as np

        key = "blk.18.ffn_down.weight"
        a, b = key + e.w.A, key + e.w.B
        x = np.zeros((16, 20), dtype="<f2")
        x[:9] = 2
        y = x.copy()
        x[13] = 4
        y[9:13] = 3
        original = {a: x, b: x.T}
        out = e.stack(original, {a: y, b: y.T})
        np.testing.assert_array_equal(out[a], out[b].T)
        np.testing.assert_array_equal(out[a][:13], y[:13])
        np.testing.assert_array_equal(out[a][13:], x[13:])
        self.assertFalse(x[9:13].any())
        y[13] = 8
        self.assertRaises(ValueError, e.stack, original, {a: y, b: y.T})

    def test_whole_is_disjoint_union(self):
        edits = {"blk.14.attn_q.weight": 1, "blk.14.ffn_norm.weight": 2}
        a = e.part(edits, e.ATTENTION)
        b = e.part(edits, e.FFN)
        self.assertEqual(len(a), 1)
        self.assertFalse(set(a) & set(b))
        self.assertEqual(a | b, e.part(edits, e.WHOLE))
        self.assertRaises(ValueError, e.part, edits, e.CONTROL)

    def test_change_every_position(self):
        lo = e.p.DIGIT
        card = [lo + 9, lo, lo + 8]
        self.assertEqual(t.shifted(card, 1), [lo + 1, lo + 1, lo + 9])
        self.assertRaises(ValueError, t.shifted, [lo] * 3, 1)
        self.assertEqual(len(set(t.shifted(card, 1)) & set(t.shifted(card, 3))), 1)

    def test_copy_controls_and_independent_outcome(self):
        command = [1, 3, 4, 5, 6, 7, 2]
        cases = [(0, None, command)] * 4
        pairs = [(tuple(command), ""), (tuple(command[2:]), "")] * 4
        self.assertEqual(r.challenge(cases, pairs), [4, 1, 4, 1, 4, 1])
        pairs[0] = ((2,), "")
        pairs[3] = ((4, 5, 6, 2), "")
        self.assertEqual(r.challenge(cases, pairs), [3, 0, 4, 1, 3, 0])
        self.assertRaises(ValueError, r.challenge, cases, pairs[:-1])

    def test_independent_resets(self):
        first = list(t.jobs())
        second = list(r.tools.jobs())
        self.assertIn(e.p.marker(e.p.RESET), first[1].requires)
        self.assertIn(first[-1].marker, second[0].requires)
        for a, b in pairwise(first + second):
            self.assertIn(a.marker, b.requires)
        self.assertNotEqual(r.tools.stage().ROOT, r.tools.earlier.stage().ROOT)
        self.assertEqual(r.tools.stage().b.PAD, e.BASE)
