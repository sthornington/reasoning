"""Test physical deletion mapping and nested evidence comparisons."""

from itertools import pairwise
from unittest import TestCase

import dense_three_fifth_report as r

t, e = r.t, r.e


class FifthDeletion(TestCase):
    def test_intervention_sites(self):
        four = [14, 15, 16, 18]
        for block, slot in ((17, 14), (20, 16), (21, 17)):
            removed, i = e.positions(four, block)
            self.assertEqual(i, slot)
            self.assertEqual(removed, tuple(sorted([*four, block])))
        self.assertRaises(ValueError, e.positions, four, 19)
        self.assertRaises(ValueError, e.positions, four[::-1], 17)

    def test_card_order_does_not_change_digits(self):
        digit = t.p.DIGIT

        def card(n):
            return [7] * 16 + [digit + n] * 3 + [8, 9]

        # Each card spans 21 tokens, ending in punctuation after its third digit.
        def line(n):
            return [7] * 17 + [digit + n] * 3 + [8]

        seq = [9] + line(1) + line(2) + line(3) + card(4)
        changed = t.reorder(seq)
        self.assertEqual(changed, [9] + line(3) + line(2) + line(1) + card(4))
        self.assertEqual(t.reorder(changed), seq)
        self.assertRaises(ValueError, t.reorder, seq[:23] + [9] + seq[23:])
        cases = [(0, seq, [5, 6] + [digit + 3] * 3)]
        tokens = [((2,), ""), ((digit + 1,) * 3, "")]
        self.assertEqual(r.positions(cases, tokens, False), [1, 0, 0, 0, 0])
        self.assertEqual(r.positions(cases, tokens, True), [0, 0, 1, 0, 0])

    def test_success_must_survive_both_orders(self):
        truth = [1, 3, 4, 5, 6, 7, 2]
        cases = [(0, None, truth)] * 4
        pairs = [(tuple(truth), ""), (tuple(truth[2:]), "")] * 8
        self.assertEqual(r.cross(cases, pairs), [4, 4, 1])
        pairs[0] = ((2,), "")
        pairs[8] = ((2,), "")
        pairs[13] = ((2,), "")
        self.assertEqual(r.cross(cases, pairs), [3, 3, 0])
        self.assertRaises(ValueError, r.cross, cases, pairs[:-1])

    def test_limit_and_repetition(self):
        no = r.card.p.tr.probe.states.WORDS["NO"][0]
        seq = [
            ((1, 2), ""),
            ((no,) * 24, ""),
            ((4, 5) * 12, ""),
            (tuple(range(10, 34)), ""),
        ]
        self.assertEqual(r.card.unfinished(seq), [74, 3, 2, 1])

    def test_isolated_runner_and_schedule(self):
        jobs = list(t.jobs(t.PANEL))
        self.assertIn(jobs[0].marker, jobs[2].requires)
        self.assertIn(jobs[1].marker, jobs[2].requires)
        for next_group in (t.jobs(t.GENERAL), r.actions.jobs()):
            ordered = [jobs[-1], *next_group]
            for a, b in pairwise(ordered):
                self.assertIn(a.marker, b.requires)
        session = r.actions.stage()
        self.assertNotEqual(session.ROOT, r.actions.original.stage(e.KEY).ROOT)
        stage = session.Engine.generate.__globals__
        self.assertIs(stage["trial"].deployment, e.deployment)
        self.assertEqual(stage["binary"](5), t.binary(5, t.TOOLS))
        for k in (t.TOOLS, t.MAIN):
            self.assertIn("l_out-20", t.program(k))
            self.assertNotIn("l_out-25", t.program(k))
