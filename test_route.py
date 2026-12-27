"""The selection and weight transfer must be reversible, even on exceptions."""

import re
import unittest

import torch
from torch import nn

from loop_tasks import puzzles
from route_report import repeatability
from route_transfer import groups, replace_outputs, transplant


class RouteTests(unittest.TestCase):
    def test_seed_intersection(self):
        def row(*hits):
            return ("", {i: int(i in hits) for i in range(6)})

        rows = {
            "teacher": row(0, 1, 2),
            "base": row(1, 2),
            "1917/plain": row(0, 1, 3, 4),
        }
        self.assertFalse(repeatability(rows))
        rows["7093/plain"] = row(0, 1, 3, 5)
        self.assertIn("| Single pass | 3 | 2 | 1 | 2 | 1 |", repeatability(rows))

    def test_controlled_wording(self):
        a, b = puzzles("route"), puzzles("route_changed")
        self.assertEqual(len(a), 640)
        for x, y in zip(a, b, strict=True):
            self.assertNotEqual(x.prompt, y.prompt)
            self.assertEqual((x.domain, x.answer), (y.domain, y.answer))
            self.assertEqual(
                re.findall("[A-P]->[A-P]", x.prompt),
                re.findall("[A-P]->[A-P]", y.prompt),
            )
            start = re.compile(r"(?:Start at|from) ([A-P])")
            self.assertEqual(start.search(x.prompt)[1], start.search(y.prompt)[1])
            self.assertEqual(
                re.findall("[A-P] or [A-P]", x.prompt),
                re.findall("[A-P] or [A-P]", y.prompt),
            )

    def test_selection(self):
        result = groups(range(26), range(25, -1, -1), 4)
        self.assertEqual(set(result["top"]), set(range(20, 26)))
        self.assertEqual(result["norm"], list(range(6)))
        self.assertEqual(set(result["weak"]), set(range(6)))
        self.assertEqual(result["recurrent"], list(range(4, 10)))
        self.assertEqual(set(result["rest"]), set(range(20)))
        self.assertEqual(len(set(result["random"])), 6)

    def test_rollback(self):
        left = [nn.Linear(1, 1, bias=False) for _ in range(2)]
        right = [nn.Linear(1, 1, bias=False) for _ in range(2)]
        for a, b in zip(left, right, strict=True):
            nn.init.constant_(a.weight, 1)
            nn.init.constant_(b.weight, 3)
        x = torch.tensor([2.0])
        for ctx in [replace_outputs(left, right), transplant([left], [right], [0])]:
            with self.assertRaises(ZeroDivisionError), ctx:
                self.assertEqual([p(x).item() for p in left], [6, 6])
                raise ZeroDivisionError()
            self.assertEqual([p(x).item() for p in left], [2, 2])
