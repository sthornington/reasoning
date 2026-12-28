import unittest

import torch

import campaign
import capacity_live as c
import record_return as r
from skills_probe import digest


class Returned(unittest.TestCase):
    def test_frozen_training_and_check_exhibits(self):
        if not r.e.MAP.exists():
            self.skipTest("Local training demonstrations are absent")
        fit, check = r.examples()
        self.assertEqual(digest([fit, check]), r.PROMPTS)
        self.assertEqual(len(fit), 24)
        self.assertEqual(len(check), 24)
        self.assertFalse({v["user"] for v in fit} & {v["user"] for v in check})

    def test_conditional_only_targets_requests_on_final_positions(self):
        base = torch.arange(96 * 8, dtype=torch.float32).view(96, 8)
        displayed = torch.zeros(24, 8)
        displayed[0, 2] = 3
        displayed[1, 5] = 10
        displayed[2, 0] = 1.5
        targets = r.objectives(base, displayed, [[i, i + 1] for i in range(0, 8, 2)])
        for values in targets.values():
            self.assertTrue(torch.equal(values[:96], base))
            self.assertFalse(values[96:, 4:].count_nonzero())
        drop = targets[r.STOP][96:, :4]
        self.assertEqual(drop[:4, 0].tolist(), [-4, 0, -3.5, -2])
        self.assertTrue(torch.allclose(targets[r.FLAT][96:, :4], drop.mean()))
        self.assertFalse(targets[r.STAY][96:].count_nonzero())
        self.assertRaises(
            ValueError, r.objectives, base, displayed[:12], [[1], [2], [3], [4]]
        )

    def test_followup_requires_full_reply(self):
        answers = [
            ["NO 2 5.3", 7, True],
            ["NO", 1, True],
            ["WEB 2002", 3, True],
            ["FACT X", 3, True],
            ["", 24, False],
        ] + [["!", 1, True]] * 19
        gold = [{"gold": "NO 2 5.3"}] * 24
        self.assertEqual(r.score(answers * 2, [gold, gold]), [[1, 1, 2, 20, 1]] * 2)
        self.assertRaises(ValueError, r.score, answers, [gold, gold])

    def test_previous_files_and_new_variants_have_trials(self):
        plan = list(campaign.plan())
        self.assertEqual(plan.count(r.job()), 1)
        self.assertIn(r.t.DONE, r.job().requires)
        for trial in r.trials():
            self.assertIn(r.DONE, trial.requires)
            self.assertGreater(plan.index(trial), plan.index(r.job()))
        for panel in c.PANELS:
            for trial in c.jobs(panel, r.m.RETURN):
                self.assertEqual(plan.count(trial), 1)
                self.assertIn(r.DONE, trial.requires)
                self.assertGreater(plan.index(trial), plan.index(r.job()))
