import unittest
from collections import Counter
from types import SimpleNamespace

import torch

import dense_reasoning_actions as actions
import dense_reasoning_output_fit as fit
from final_action import final_action

tokens = fit.tokens
q = fit.b.q


class Replies(unittest.TestCase):
    def test_only_completed_single_command(self):
        choices = ("A", "B")
        for text in ("X then A", "X\nA", "Scan X: A"):
            self.assertEqual(final_action(text, True, choices), "A")
            self.assertEqual(final_action(text, False, choices), text)
        for text in (
            "X",
            "A or B",
            "A, then B",
            "A B",
            "A A",
            "A.",
            "B now",
            "toolA",
            "Choice a",
            "",
        ):
            self.assertEqual(final_action(text, True, choices), text)
        self.assertEqual(
            final_action("Decision YES", True, ("YES", "NO", "UNKNOWN")), "YES"
        )
        self.assertEqual(
            final_action("NO. Decision YES", True, ("YES", "NO", "UNKNOWN")),
            "NO. Decision YES",
        )

    def test_no_new_turns(self):
        cases = [v for v in q.panel() if v.skill == q.PLAY and v.pair == 0]
        move = cases[0].move
        bad = [("Scan " + move, 2, True)]
        result = (q.score(cases, bad, []), bad, [], 1.0)
        self.assertEqual(actions.replay(cases, result), result)
        good = [(move, 2, True)]
        follow = [
            ("Exit " + cases[1].target, 3, True),
            ("Exit " + cases[1].target, 3, False),
        ]
        observed = actions.replay(
            cases, (q.score(cases, good, follow), good, follow, 1.0)
        )
        self.assertEqual(observed[1], good)
        self.assertEqual(observed[2], [(cases[1].target, 3, True), follow[1]])
        self.assertTrue(all(x == (True, False) for x in observed[0].values()))

    def test_shuffle(self):
        keys = ["A", "B"] * 12
        rows = list(range(24))
        result = tokens.redistribute(keys, rows)
        self.assertNotEqual(result, rows)
        self.assertEqual(result, tokens.redistribute(keys, rows))
        self.assertEqual(
            Counter(zip(keys, result, strict=True)),
            Counter(zip(keys, rows, strict=True)),
        )

    def test_alignment(self):
        tok = SimpleNamespace(pad_token_id=15, eos_token_id=9)
        rows = [(None, [1, 2, 7], [7, 9]), (None, [3, 4, 5, 6], [4, 5, 6, 9])]
        ids, mask, y = tokens.batch(rows, tok, "cpu")
        self.assertEqual(ids[0].tolist(), [15, 1, 2, 7])
        self.assertEqual(mask[0].tolist(), [0, 1, 1, 1])
        self.assertEqual(y.tolist(), [[-1, -1, 7, 9], [4, 5, 6, 9]])
        with self.assertRaises(ValueError):
            tokens.batch([(None, [4, 6], [3, 9])], tok, "cpu")


class Fit(unittest.TestCase):
    def test_normalization_derivative(self):
        h = torch.randn(4, 11, dtype=torch.float64, requires_grad=True)
        x = torch.randn(4, 11, dtype=torch.float64)
        expected = torch.nn.functional.rms_norm(h, (11,), eps=1e-4)
        (g,) = torch.autograd.grad((expected * x).sum(), h)
        torch.testing.assert_close(g, fit.derivative(h, x, 1e-4))

    def test_strongest_rival_includes_the_stop(self):
        norm = torch.nn.RMSNorm(3, eps=1e-6)
        norm.variance_epsilon = 1e-6
        weights = torch.eye(3)
        h = torch.tensor(
            [[1.0, 0.0, 2.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]], requires_grad=True
        )
        y = torch.tensor([0, 0, 2])
        gap, g = fit.losses(h, y, weights, norm)
        scored = norm(h)
        rival = torch.tensor([2, 1, 0])
        correct = scored[torch.arange(3), y] - scored[torch.arange(3), rival]
        torch.testing.assert_close(gap, correct)
        torch.testing.assert_close(g, torch.autograd.grad(correct.sum(), h)[0])
        self.assertEqual(fit.pieces(gap, y, 2), [1, 1])
