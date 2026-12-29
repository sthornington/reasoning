"""Verify the intervention, counterfactual labels and untouched confirmation test."""

import unittest

import numpy as np
import torch

import campaign
import rule_strength as s
import rule_strength_report as t


class Strength(unittest.TestCase):
    def test_power_of_two_only_changes_both_q4_fields(self):
        rows = np.arange(3 * 144, dtype=np.uint8).reshape(3, 144)
        rows[:, :4].view("<f2")[:] = [0.25, 0.75]
        out = s.scaled(rows, 2.0)
        np.testing.assert_array_equal(out[:, 4:], rows[:, 4:])
        np.testing.assert_array_equal(out[:, :4].view("<f2"), [[0.5, 1.5]] * 3)
        np.testing.assert_array_equal(s.scaled(out, 0.5), rows)
        self.assertRaises(ValueError, s.scaled, rows, 3)
        self.assertRaises(ValueError, s.scaled, rows[:, :143], 0.5)
        rows[0, 0:2] = [1, 0]
        self.assertRaises(ValueError, s.scaled, rows, 0.5)

    def test_intervene_at_last_prompt_tokens_only(self):
        data = torch.arange(1, 31).reshape(2, 3, 5).float()
        before = data.clone()
        pos = torch.arange(2), torch.tensor([2, 0])
        out = s.branch(pos, [1, 3], 0.5)(None, (), data)
        self.assertTrue(torch.equal(before, data))
        before[0, 2, [1, 3]] *= 0.5
        before[1, 0, [1, 3]] *= 0.5
        self.assertTrue(torch.equal(out, before))

    def test_distinguish_pairwise_win_from_four_way_win(self):
        for panel in s.PANELS.values():
            qs = s.edit.swaps.cases(panel)
            ids = s.identities(qs)
            self.assertEqual(len(ids), 96)
            for i, names in enumerate(ids):
                self.assertEqual(names[0], ids[i ^ 1][1])
                self.assertEqual(len(set(names)), 4)
            records = [
                {"uid": q.uid, "done": True, "correct": True, "pred": q.answer}
                for q in qs
            ]
            records[0].update(pred=s.r.NAMES[ids[0][2]], correct=False)
            arr = [[4, 2, 3, 1]] * 96
            arr[0] = [3, 2, 4, 1]
            self.assertEqual(
                t.failures(qs, records, arr, {0, 1}), [2, 2, 1, 1, 1, 1, 1]
            )
            self.assertEqual(t.solved(arr), set(range(1, 48)))
            self.assertRaises(ValueError, t.margin, [1, 2])

    def test_ties_rival_order_and_signed_change(self):
        table = {
            s.BASE: [[3, 2, 1, 0], [2, 1, 2, 2], [4, 2, 3, 0], [1, 0, 2, 3]],
            "Isolated": [[4, 3, 2, 1], [2, 3, 1, 1], [1, 3, 4, 2], [1, 2, 0, 3]],
            s.HALF: [[2, 3, 0, 0]] * 4,
            s.DOUBLE: [[4, 2, 1, 0]] * 4,
        }
        self.assertEqual(t.slope(table), [3, 1, 1, 2, 0])
        self.assertEqual(t.diagnostic(table, s.DOUBLE), [2, 2, 0, 2, 0, 0, 0])

    def test_freeze_both_files_before_confirmation(self):
        plan = list(campaign.plan())
        self.assertEqual(len(plan), len({x.marker for x in plan}))
        self.assertLess(plan.index(s.confirm.prepare()), plan.index(s.job()))
        for k in s.FACTORS:
            self.assertEqual(s.t.receipt(k), s.DONE)
            self.assertIn(s.DONE, s.confirm.s.direct.job(k).requires)
        for k in s.confirm.FILES:
            task = s.confirm.job(k, 768)
            self.assertIn(s.DONE, task.requires)
            self.assertGreater(plan.index(task), plan.index(s.job()))
