"""Paired teacher budgets must start fresh and stay independent of student inference."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rule_direct as d
import rule_switch as r
import teach_large


class Engine:
    def __init__(self, context, memory_fraction):
        self.thinking = False
        self.calls = []
        self.context = context
        self.fraction = memory_fraction

    def generate(self, requests, limit):
        self.calls.append((self.thinking, requests, limit))
        return [("invented", 1, True) for _ in requests]


class Budgets(unittest.TestCase):
    def test_same_teacher_separate_requests(self):
        teacher = Engine(1536, 0.695)
        tasks = r.validate_cases()["eval"]
        tokens = {(r.live.DIRECT, q.prompt): [1, 2] for q in tasks}

        def plans(k, split="eval"):
            self.assertEqual((k, split), ("teacher", "eval"))
            return {
                "role": k,
                "mode": "ordinary",
                "cases": r.digest(tasks),
                "model": "test",
                "batch": 24,
                "inputs": r.digest(
                    (sorted(tokens), [tokens[a] for a in sorted(tokens)])
                ),
                "layouts": r.digest((r.live.GAME, [])),
            }

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(r, "ROOT", Path(temp)),
            patch.object(r, "spec", side_effect=plans),
            patch.object(r, "cached", return_value=tokens),
            patch.object(teach_large, "LargeTeacher", return_value=teacher) as factory,
        ):
            r.run("teacher", "eval")
            factory.assert_called_once_with(context=1536, memory_fraction=0.695)
            self.assertEqual(len(teacher.calls), 8)
            for high, low in zip(teacher.calls[:4], teacher.calls[4:], strict=True):
                self.assertEqual(high[1], low[1])
                self.assertEqual((high[0], high[-1]), (True, 768))
                self.assertEqual((low[0], low[-1]), (False, 24))
            self.assertTrue(teacher.thinking)
            self.assertEqual(sum(r.checked("teacher")[1].values()), 0)
            self.assertEqual(sum(d.checked("teacher")[1].values()), 0)
            self.assertNotEqual(d.marker("teacher"), r.marker("teacher"))

    def test_teacher_is_never_a_student(self):
        with (
            self.assertRaises(ValueError),
            r.live.runner({"role": "student"}, teacher_engine=object()),
        ):
            pass
