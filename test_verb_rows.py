"""Matched evidence, budget charges and physical row rollback."""

import unittest
from unittest.mock import patch

import torch

import campaign
import capacity_live as live
import capacity_starts as starts
import verb_boundary as b
import verb_rows as r


class VerbTest(unittest.TestCase):
    def test_exact_commands_and_control(self):
        gold = "WEB 2024-08"
        self.assertEqual(b.classify(" WEB 2024-08 ", True, gold), "exact")
        self.assertEqual(b.classify("WEB2024-08", True, gold), "argument")
        self.assertEqual(b.classify("WEB 2024-09", True, gold), "argument")
        self.assertEqual(b.classify("YES 1 2", True, gold), "verdict")
        self.assertEqual(b.classify(gold, False, gold), "timeout")
        self.assertEqual(b.classify("FACT name", True, gold), "other")
        v = ["exact"] * 24
        v[1], v[12] = "argument", "other"
        self.assertEqual(b.stats(v), [11, 11, 10, 1, 0, 1, 0])
        self.assertRaises(ValueError, b.stats, v[:-1])

    def test_prefix_counts_toward_budget(self):
        head = b.VERBS["WEB"]
        tail = {"tokens": [9] * 21 + [2], "tokens_predicted": 22}
        ids = b.restore(head, tail)
        self.assertEqual(ids["tokens"], head + tail["tokens"])
        self.assertEqual(ids["tokens_predicted"], 24)
        self.assertRaises(
            ValueError, b.restore, head, {"tokens": [9] * 23, "tokens_predicted": 23}
        )
        self.assertRaises(ValueError, b.restore, [2], tail)
        self.assertRaises(ValueError, b.restore, [101], tail)
        self.assertRaises(ValueError, b.restore, head, {**tail, "tokens_predicted": 3})

    def test_full_vocabulary_competition_and_no_protected_targets(self):
        # The right request beats the other request but loses to a third token.
        logits = torch.zeros(8, 5)
        logits[2, 4] = 11
        logits[2, 0] = 3
        logits[4, 0] = 9
        logits[4, 1] = 2
        loc = torch.arange(0, 8, 2)
        shifts = r.targets(logits, loc, n=1, select=[0, 1])
        matched = shifts["matched"]
        self.assertEqual(matched[2].tolist(), [12.0, 0.0])
        self.assertEqual(matched[4].tolist(), [0.0, 11.0])
        self.assertTrue(torch.equal(shifts["reversed"][2], matched[4]))
        for v in shifts.values():
            self.assertTrue(torch.allclose(v.sum(0), matched.sum(0)))
            self.assertFalse(v[[1, 3, 5, 6, 7]].any())
        self.assertFalse(matched[0].any())
        self.assertTrue(torch.allclose(shifts["pooled"][0], matched.sum(0) / 3))
        fits = r.solve(torch.eye(8), shifts)
        for name, rows in fits.items():
            self.assertTrue(torch.allclose(rows.T, shifts[name] / (1 + r.RIDGE)))

    def test_changed_inputs_revert_on_failure(self):
        old = torch.eye(5)
        w = old.clone()
        with patch.object(r, "SELECT", [1, 4]):
            with (
                self.assertRaisesRegex(RuntimeError, "simulate"),
                r.change(w, torch.zeros((2, 5))),
            ):
                self.assertFalse(w[[1, 4]].any())
                self.assertTrue(torch.equal(w[[0, 2, 3]], old[[0, 2, 3]]))
                raise RuntimeError("simulate")
            self.assertTrue(torch.equal(w, old))

    def test_queue(self):
        jobs = list(campaign.plan())
        for key in b.BASES:
            self.assertEqual(jobs.count(b.job(key)), 1)
        for n in r.vote.slots.SIZES:
            fit = r.job(n)
            self.assertEqual(jobs.count(fit), 1)
            self.assertNotIn(b.marker(str(n)), fit.requires)
            for method in r.METHODS:
                k = r.key(n, method)
                for task in ("direct", "fresh", "deliberating"):
                    (trial,) = live.jobs(task, [k])
                    self.assertEqual(jobs.count(trial), 1)
                    self.assertLess(jobs.index(fit), jobs.index(trial))
                    self.assertIn(fit.marker, trial.requires)
                (replay,) = starts.jobs([k])
                self.assertIn(live.marker(k, "direct"), replay.requires)
                self.assertEqual(jobs.count(replay), 1)
