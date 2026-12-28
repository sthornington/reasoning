"""Check update signs, token boundaries, free criteria and common controls."""

import unittest

import torch

import campaign
import capacity_live as live
import evidence_match_live as trial
import evidence_weight as w

e = w.e


class EvidenceWeight(unittest.TestCase):
    def test_penalty_switches_the_command_in_both_directions(self):
        lengths = [3, 2, 4, 2]
        scores = torch.zeros(sum(lengths), e.YES + 1, requires_grad=True)
        starts = [0, 3, 5, 9]
        objective = w.penalty(scores, lengths, 0)
        objective.backward()
        self.assertEqual(
            scores.grad[starts, e.WEB].sign().tolist(), [1.0, -1.0, -1.0, 1.0]
        )
        self.assertEqual(
            scores.grad[starts, e.YES].sign().tolist(), [-1.0, 1.0, 1.0, -1.0]
        )
        self.assertEqual(
            scores.grad[starts, e.NO].sign().tolist(), [-1.0, 1.0, 1.0, -1.0]
        )
        self.assertEqual(int(scores.grad.count_nonzero()), 12)
        shifted = scores.detach().clone()
        shifted[starts, e.WEB] += 1.0
        self.assertAlmostEqual(
            float(w.penalty(shifted, lengths, 4)), float(objective.detach()), places=5
        )
        self.assertLess(
            float(w.penalty(shifted - scores.grad, lengths, 44)),
            float(objective.detach()),
        )
        self.assertEqual(float(w.penalty(shifted, lengths, 48)), 0)
        self.assertRaises(ValueError, w.penalty, scores, lengths, 1)

    def test_whole_display_failures_survive_high_marginal_scores(self):
        rows = [{"gold": "yes"} for _ in range(e.COUNT)]
        responses = [("yes", 2, True)] * e.COUNT
        self.assertEqual(
            trial.count(rows, responses),
            {"match": 24, "miss": 24, "four": 12, "eight": 6, "others": [12] * 4},
        )
        for i in (2, 7, 64):
            responses[i] = ("", 24, False)
        self.assertEqual(
            trial.count(rows, responses),
            {
                "match": 23,
                "miss": 23,
                "four": 10,
                "eight": 5,
                "others": [12, 11, 12, 12],
            },
        )
        self.assertRaises(ValueError, trial.count, rows, responses[:-1])
        responses[0] = ("yes", 1, False)
        self.assertRaises(ValueError, trial.count, rows, responses)

    def test_no_evaluation_labels_enter_the_fit(self):
        plan = list(campaign.plan())
        self.assertEqual(w.job().requires, (e.MAP,))
        self.assertEqual(plan.count(w.job()), 1)
        self.assertLess(plan.index(e.job()), plan.index(w.job()))
        for entry in trial.jobs():
            self.assertEqual(plan.count(entry), 1)
            self.assertTrue(
                all(
                    any(j.marker == ref for j in plan[: plan.index(entry)])
                    for ref in entry.requires
                )
            )
        for mode in live.PANELS:
            for entry in live.jobs(mode, w.m.MATCH):
                self.assertIn(w.DONE, entry.requires)
                self.assertEqual(plan.count(entry), 1)
                self.assertLess(plan.index(w.job()), plan.index(entry))
