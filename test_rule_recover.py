"""Exercise alignment, mediation, training budgets and strict play without real cases."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import answer_reserve as reserve
import rule_recover_holdout as holdout
import rule_recover_report as report
import rule_recover_trial as trial
import rule_sequence_games as game

fit = trial.fit
m = trial.m


class RecoveryTests(TestCase):
    def test_time_alignment(self):
        self.assertEqual(m.offsets([3, 2, 2, 3]), [5, 6, 6, 7, 8, 0, 1, 3, 4, 4])
        self.assertRaises(ValueError, m.offsets, [2, 2])

    def test_bands(self):
        keep = [0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 16, 17, 20, 21, 22, 23, 25]
        start = m.first_gap(keep)
        self.assertEqual(start, 7)
        costs = [0] * start + list(range(11))
        result = m.choose(costs, start)
        self.assertEqual(result["mapped"], [8, 11, 14, 17])
        self.assertTrue(set(result["mapped"]).isdisjoint(result["random"]))
        self.assertEqual(result, m.choose(costs, start))
        self.assertEqual(len(set(result["spread"])), 16)
        self.assertRaises(ValueError, m.choose, costs, 15)
        self.assertRaises(ValueError, m.choose, [1] + costs[1:], start)
        self.assertRaises(ValueError, m.choose, [0] * 17 + [float("nan")], start)

    def test_control_beats_baseline(self):
        data = {
            kind: {"loss": 3, "effects": [[1, 4], [3, 1]]} for kind in m.inputs.KINDS
        }
        scores, effects = m.measures(data, 2)
        self.assertEqual(scores, [2, -2])
        self.assertEqual(effects, [[2, 3], [0, -2]])
        data["web"]["effects"].pop()
        self.assertRaises(ValueError, m.measures, data, 2)

    def test_control_length(self):
        import torch

        old = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        aligned = old + torch.tensor([[3.0, 4.0], [0, 0]])
        wrong = old + torch.tensor([[0.0, 2.0], [0, 0]])
        diff = m.replacement(old, aligned, wrong) - old
        self.assertTrue(torch.equal(diff, torch.tensor([[0.0, 5.0], [0.0, 0.0]])))
        self.assertRaises(ValueError, m.replacement, old, aligned, old)

    def test_loss(self):
        w = fit.weights([13, 14, 35, 56, 2], True)
        self.assertAlmostEqual(sum(w[:3]), 0.5)
        self.assertAlmostEqual(sum(w[3:]), 0.5)
        self.assertEqual(fit.weights([44, 2], False), [0.5, 0.5])
        self.assertRaises(ValueError, fit.weights, [35, 56, 2], True)
        self.assertRaises(ValueError, fit.weights, [55, 34], False)

    def test_site_budget_and_restoration(self):
        import torch

        blocks = torch.nn.ModuleList()
        for _ in range(18):
            block = torch.nn.Module()
            block.mlp = torch.nn.Module()
            block.mlp.down_proj = torch.nn.Linear(32, 12, bias=False)
            blocks.append(block)
        body = SimpleNamespace(
            layers=blocks, config=SimpleNamespace(num_hidden_layers=len(blocks))
        )
        engine = SimpleNamespace(model=SimpleNamespace(model=body))
        params = []
        for sites in [list(range(16)), [0, 1, 3, 5]]:
            ab = fit.init(sites, width=32, height=12, device="cpu")
            params.append(sum(v.numel() for pair in ab for v in pair))
        self.assertEqual(params, [64 * 44] * 2)
        x = torch.ones((3, 32))
        back = blocks[1].mlp.down_proj
        raw = back(x)
        with (
            self.assertRaisesRegex(RuntimeError, "restore"),
            m.reduced(engine, list(range(1, 18))),
        ):
            self.assertIs(body.layers[0], blocks[1])
            with fit.attach(engine, sites, ab):
                self.assertTrue(torch.equal(raw, back(x)))
                ab[0][1].detach().fill_(0.5)
                self.assertFalse(torch.equal(raw, back(x)))
                raise RuntimeError("restore")
        self.assertIs(body.layers, blocks)
        self.assertEqual(body.config.num_hidden_layers, 18)
        self.assertTrue(torch.equal(raw, back(x)))

    def test_replay_dependencies(self):
        for k in m.BASES:
            jobs = list(trial.jobs(k))
            self.assertEqual(len({j.marker for j in jobs}), 11)
            for job in jobs:
                self.assertIn(fit.marker(k), job.requires)
                if job.command[-1] == "fresh":
                    for panel in trial.live.PANELS:
                        self.assertIn(trial.marker(k, "reset", panel), job.requires)
        self.assertRaises(ValueError, trial.marker, m.BASES[0], "reset", "fresh")

    def test_short_generation(self):
        engine = Mock()
        engine.complete.return_value = [{"tokens": [10, 12, 14]}]
        engine.decode.return_value = ("", 3, False)
        final = Mock()
        final.complete.return_value = [{"tokens": [24, 2]}]
        final.decode.return_value = ("ok", 2, True)
        self.assertEqual(
            reserve.generate(engine, final, [[34]], cap=3),
            [reserve.Reply("ok", 8, True, "limit")],
        )
        engine.complete.assert_called_once_with([[34]], 3)
        final.complete.assert_called_once_with(
            [[34, 10, 12, 14, *reserve.END]], reserve.LIMIT
        )
        self.assertRaises(ValueError, reserve.generate, engine, final, [[34]], cap=0)
        self.assertRaises(
            ValueError, reserve.generate, engine, final, [[34]], cap=reserve.CAP + 1
        )

    def test_new_panel(self):
        cases, layouts = holdout.panel()
        self.assertEqual((len(cases), len(layouts)), (112, 12))
        self.assertEqual(len({q.domain for q in cases}), 7)
        self.assertRaises(
            ValueError, holdout.validate, {"ids": [], "digest": holdout.PINNED}
        )
        jobs = list(holdout.jobs())
        self.assertEqual(len({j.key for j in jobs}), 11)
        self.assertEqual(len(holdout.EDITED), 6)
        self.assertEqual(jobs[1].command[0], "./vllm-run")
        for item in jobs[2:]:
            self.assertIn(holdout.marker("teacher"), item.requires)
            self.assertEqual(item.command[0], "flock")
        self.assertRaises(ValueError, holdout.marker, "untrained")

    def test_history_only(self):
        first = [[[5], [i, 2]] for i in range(12)]
        modified = []
        for i in range(fit.lessons.STEPS):
            other = first.copy()
            j = 1 + 6 * (i % 2)
            other[j] = [[6], [j, 2]]
            modified.append([other, []])
        original = [[first, []]] * len(modified)
        fit.opening.compare(original, modified)
        modified[-1][0][7][1][0] = 8
        self.assertRaises(ValueError, fit.opening.compare, original, modified)
        self.assertRaises(ValueError, fit.opening.compare, original, original)
        self.assertEqual(len({j.key for j in trial.openings(m.BASES[0])}), 13)

    def test_initial_route(self):
        kinds = ["web", "web", "catalog", "read"]
        questions = [
            {"uid": i, "need": v, "name": "n", "month": "m"}
            for i, v in enumerate(kinds)
        ]
        replies = [
            {"uid": i, "actions": [a]}
            for i, a in enumerate(
                [("web", "wrong"), ("web", "m"), ("facts", "n"), ("answer", "v")]
            )
        ]
        self.assertEqual(
            report.first_moves(replies, questions), [1, 2, 1, 0, 1, 1, 2, 1]
        )
        self.assertRaises(ValueError, report.first_moves, replies[::-1], questions)

    def test_turn_failure(self):
        records = [
            {"moves": moves, "done": done, "final": answer, "correct": answer == "ABC"}
            for moves, done, answer in [
                ("AB", True, "ABC"),
                ("AB", True, "A,BC"),
                ("AB", True, "ACB"),
                ("", False, ""),
                ("", True, ""),
                ("A", False, ""),
                ("A", True, ""),
                ("AB", False, ""),
                ("AB", True, "AAB"),
            ]
        ]
        self.assertEqual(game.partition(records, [("ABC", "123", "123")] * 9), [1] * 9)
