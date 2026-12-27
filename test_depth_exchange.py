"""Counterfactual, control, independent solution and rollback checks for six tables."""

import re
import unittest

import torch

from depth_exchange import CHUNK, SPAN, STARTS, move_update, permutations, selected
from relay_depth import STUDY
from relay_report import depth_scores
from relay_study import panel


class DepthChecks(unittest.TestCase):
    def test_held_out_steps_and_independent_solutions(self):
        seen = set()
        for split, (_, n, levels) in STUDY.items():
            cases = panel(split)
            self.assertEqual(len(cases), n * len(levels) * 3)
            self.assertEqual(len({q.prefix for q in cases}), n)
            self.assertFalse(seen.intersection(q.prefix for q in cases))
            seen.update(q.prefix for q in cases)
            answers = [{"uid": q.uid, "answer": q.gold, "done": True} for q in cases]
            counts = depth_scores(answers, split)
            for d in levels:
                self.assertEqual(len(counts[d][1]), n)
                self.assertEqual(sum(counts[d][2:]), 0)
            for q in cases:
                x = re.search(r"(?:Start at|Begin on) ([A-Z])", q.prompt)[1]
                count = int(re.search(r"(?:first|after step) ([0-9])", q.prompt)[1])
                for line in q.prefix.splitlines()[:count]:
                    x = re.search(x + r" -> ([A-Z])", line)[1]
                self.assertEqual(x, q.gold)
        self.assertIn(5, STUDY["depth_final"][2])
        self.assertNotIn(5, STUDY["depth_fit"][2])

    def test_measure_error_type_and_early_stop(self):
        qs = panel("distance")
        rows = [{"uid": q.uid, "answer": q.gold, "done": True} for q in qs]
        rows[0]["answer"] = qs[1].gold
        rows[1]["answer"] = qs[4].gold
        rows[2]["answer"] = qs[7].gold
        rows[3]["answer"] = qs[0].gold
        rows[4]["answer"] = "bad"
        rows[5].update(answer="", done=False)
        result = depth_scores(rows)
        self.assertEqual(result[2][2:], [1, 0, 1, 1, 0, 0])
        self.assertEqual(result[4][2:], [0, 1, 0, 0, 1, 1])
        self.assertEqual(len(result[6][1]), 24)
        with self.assertRaises(ValueError):
            depth_scores(rows[::-1])

    def test_each_factor_changes_alone(self):
        for kind in ("depth", "start"):
            pairs = set()
            for perm in permutations(kind):
                self.assertEqual(sorted(perm), list(range(CHUNK)))
                for i, j in enumerate(perm):
                    self.assertEqual(i // 9, j // 9)
                    self.assertEqual(i % 3 == j % 3, kind == "depth")
                    self.assertEqual(i // 3 == j // 3, kind == "start")
                    pairs.add((i, j))
            self.assertEqual(len(pairs), CHUNK * 2)

    def test_window_moves_update_only(self):
        class Twice(torch.nn.Module):
            def forward(self, x):
                return x + x

        chain = torch.nn.Sequential(*[Twice() for _ in range(SPAN)])
        donors = next(permutations("depth"))
        x = torch.arange(CHUNK * 4, dtype=torch.float32).reshape(CHUNK, 2, 2)
        before = chain(x)
        with self.assertRaisesRegex(ValueError, "test"), move_update(chain, 0, donors):
            y = chain(x)
            self.assertTrue(y[:, 0].equal(before[:, 0]))
            self.assertTrue(y[:, 1].equal(x[:, 1] + (before - x)[donors, 1]))
            raise ValueError("test")
        self.assertTrue(chain(x).equal(before))

    def test_choice_uses_step_effect_only(self):
        effects = {
            str(s): {"depth": [v], "start": [w]}
            for s, v, w in zip(STARTS, (-30, 1, 0), (33, 0, 4), strict=True)
        }
        self.assertEqual(selected(effects), STARTS[1])
