"""Counterfactual, control, independent solution and rollback checks for six tables."""

import re
import unittest

import torch

from depth_exchange import CHUNK, SPAN, STARTS, move_update, permutations, selected
from relay_depth import STUDY
from relay_report import depth_scores
from relay_study import panel


class DepthChecks(unittest.TestCase):
    def test_start_permutations_account_for_collapsed_and_missing_replies(self):
        from itertools import permutations as assignments

        from relay_report import start_control

        for split in ("distance", "depth_final"):
            qs = panel(split)
            rows = [{"uid": q.uid, "answer": q.gold, "done": True} for q in qs]
            rows[1]["answer"] = rows[2]["answer"] = qs[0].gold
            stride = 3 * len(STUDY[split][2])
            rows[stride]["answer"] = qs[stride + 1].gold
            rows[2 * stride].update(done=False, answer="")
            rows[3 * stride]["answer"] = qs[3 * stride + 3].gold
            stage, right, expected, distinct, delta = start_control(rows, split, 2)
            self.assertEqual((stage, right, distinct), (70, 67, [1, 1, 20]))
            self.assertEqual(delta[0], 0)
            self.assertAlmostEqual(sum(delta) / 24, 100 * (right - expected) / 72)
            shuffled = [
                sum(
                    rows[i + j]["answer"] == qs[i + k].gold
                    for i in range(0, len(qs), stride)
                    for j, k in enumerate(perm)
                )
                for perm in assignments(range(3))
            ]
            self.assertAlmostEqual(sum(shuffled) / 6, expected)
            with self.assertRaises(ValueError):
                start_control(rows[::-1], split, 2)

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
