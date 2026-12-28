"""Frozen model controls for conditional recovery of missing search calls."""

import unittest

import torch

import exchange_answers as e
import restore_web as w
import restore_web_report as report


class RestoreSearch(unittest.TestCase):
    def test_first_token_and_calls_use_the_same_question(self):
        cases = [
            {
                "uid": str(i),
                "condition": "card",
                "month": "target",
                "name": n,
                "above": True,
            }
            for i, n in enumerate(["C", "B", "A"])
        ]
        recs = [
            {"uid": str(i), "actions": [record]}
            for i, record in enumerate(
                [["web", "target"], ["invalid", ""], ["web", "wrong"]]
            )
        ]
        starts = [False, True, True, False, True, False]
        self.assertEqual(report.outcomes(cases, recs, starts), [2, 2, 1, 1, 1])
        self.assertRaises(ValueError, report.outcomes, cases, recs[::-1], starts)
        self.assertRaises(ValueError, report.outcomes, cases, recs, starts[:4])

    def test_pair_counts_need_a_conditional_start(self):
        v = {
            "margin": [3.0, 2.0, 1.0, -1.0, -2.0, 1.0],
            "start": [True, True, True, False, False, True],
        }
        self.assertEqual(report.frequency(v), [2, 2, 1])
        self.assertEqual(report.effects(v, v), ["+0.000"] * 3)

    def test_margin_checks_all_competitors_and_ties(self):
        x = torch.tensor(
            [[3.0, 0.0, 2.0, 1.0], [3.0, 5.0, 8.0, 7.0], [1.0, 1.0, 0.0, 0.0]]
        )
        saved = x.clone()
        data = w.measure(x, web=(1, 2))
        self.assertEqual(data["margin"], [-1.0, 1.0, 0.0])
        self.assertEqual(data["start"], [False, True, False])
        self.assertTrue(torch.equal(x, saved))
        trial = {k: v * 16 for k, v in data.items()}
        w.validate_measure(trial)
        trial["start"][0] = True
        self.assertRaises(ValueError, w.validate_measure, trial)

    def test_guard_against_promoting_search_everywhere(self):
        base = {"margin": [0.0, 0.0] * 24}

        def layer(a, b):
            return {"all": {"margin": [a, b] * 24}}

        layers = {str(i): layer(0.1, 0) for i in range(26)}
        for left, _ in w.x.RANGES:
            layers[str(left)] = layer(7, 7)
            layers[str(left + 1)] = layer(2, -1)
        panel = {"base": base, "layers": layers}
        self.assertEqual(w.compare(base, layers["1"]["all"]), (2, -1, 2))
        picked, quiet = w.select(panel)
        self.assertEqual((picked, quiet), ([1, 7, 14, 20], [0, 6, 13, 19]))
        k, control, reverse = w.FILES
        self.assertEqual(
            w.plan(panel),
            {
                k: (w.FIT, w.RAW, picked),
                control: (w.FIT, w.RAW, quiet),
                reverse: (w.RAW, w.FIT, picked),
            },
        )

    def test_activation_equals_weight_and_restores(self):
        module = torch.nn.Linear(2, 3, bias=False)
        x = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2)
        matrix = torch.ones_like(module.weight)
        pos = (torch.arange(2), torch.tensor([1, 3]))
        before = module(x)
        all_tokens = torch.nn.functional.linear(x, matrix)
        expected = before.clone()
        expected[pos] = all_tokens[pos]
        for at, target in ((pos, expected), (None, all_tokens)):
            with module.register_forward_hook(w.condition(matrix, at)):
                self.assertTrue(torch.equal(module(x), target))
            self.assertTrue(torch.equal(module(x), before))

    def test_dependencies(self):
        jobs = {j.command[-1]: j for j in e.jobs()}
        for k in w.FILES:
            self.assertIn(w.DONE, jobs[k].requires)
            self.assertEqual(w.t.receipt(k), w.DONE)
        self.assertEqual(w.job().requires, (w.d.marker(w.FIT), w.d.marker(w.RAW)))
