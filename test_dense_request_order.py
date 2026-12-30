"""Check permutation identity, exact replay criteria and repeatable changes."""

import unittest
from itertools import pairwise

import dense_request_order as b
import dense_request_order_report as r


class RequestOrder(unittest.TestCase):
    def test_stopping_groups(self):
        def item(pred, ok, state):
            return (
                {"pred": pred, "done": True, "domain": "grid", "correct": ok},
                [3, state],
            )

        a = {
            1: item("X", True, "closed"),
            2: item("A", False, "limit"),
            3: item("D", False, "limit"),
        }
        z = {
            1: item("x", True, "closed"),
            2: item("B", False, "limit"),
            3: item("C", True, "closed"),
        }
        by = r.by_state(a, z)
        self.assertEqual(by["all", "closed"], [1, 0, 1, 0, 0, 0])
        self.assertEqual(by["grid", "limit"], [1, 1, 0, 0, 0, 1])
        self.assertEqual(by["all", "different"], [1, 1, 0, 1, 0, 0])
        with self.assertRaises(ValueError):
            r.by_state(a, {})

    def test_permutation(self):
        before = b.indices(b.FIRST)
        self.assertEqual(before, b.indices(b.REPEAT))
        shuffled = b.indices(b.CHANGED)
        for original, mixed in zip(before, shuffled, strict=True):
            self.assertEqual(original, sorted(mixed))
            self.assertNotEqual(original, mixed)
        game_ids = shuffled[1]
        cases = [
            {"uid": str(index), "moves": str(k * 11)}
            for index, k in enumerate(game_ids)
        ]
        out = b.restore_games(cases, game_ids)
        self.assertEqual(
            out, {str(i): {"uid": str(i), "moves": str(i * 11)} for i in range(24)}
        )
        with self.assertRaises(ValueError):
            b.restore_games(cases, [0] * 24)

    def test_shared(self):
        original = ({0, 1, 6}, {1, 2, 4, 5})
        mixed = ({0, 4, 5}, {1, 2, 6})
        gold = set(range(5))
        self.assertEqual(r.change(gold, *original), [3, 4, 5, 3, 2, 2, 1, 5])
        self.assertEqual(r.repeat(gold, original, mixed), [2, 2, 1, 1, 2, 1, 1])

    def test_exact(self):
        def data(name, length, game):
            return (
                {},
                {"q": ({"done": True, "pred": name}, [length, "limit"])},
                {"0": game},
                [[6, "closed"]],
            )

        original = data("A", 42, "B")
        self.assertEqual(r.compare_calls(original, original), [0, 0, 0, "yes"])
        self.assertEqual(
            r.compare_calls(original, data("a ", 43, "B")), [0, 1, 0, "no"]
        )
        self.assertEqual(r.compare_calls(original, data("B", 42, "D")), [1, 1, 1, "no"])

    def test_dependencies(self):
        jobs = list(b.jobs())
        self.assertEqual(len(jobs), 4)
        self.assertEqual(set(jobs[0].requires), {b.marker(a, b.FIRST) for a in b.ARMS})
        for a, z in pairwise(jobs):
            self.assertIn(a.marker, z.requires)
