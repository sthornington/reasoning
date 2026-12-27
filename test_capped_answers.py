"""Account for every generated token without retaining any private text."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import capped_answers as ca


class CappedTests(unittest.TestCase):
    def test_first_stop_wins(self):
        stops = {2: "eos", 35: "closed"}
        self.assertEqual(ca.segment([41, 42, 35, 2], stops), ([41, 42], "closed", 3))
        self.assertEqual(ca.segment([2, 41, 35], stops), ([], "eos", 1))
        self.assertEqual(ca.segment([42], stops), ([42], "cap", 1))

    def test_budget_and_same_final_prompt(self):
        class Tok:
            @staticmethod
            def decode(tokens, **kwargs):
                return {1: "A", 2: "", 3: "B"}[tokens[0]]

        engine = SimpleNamespace(tok=Tok())
        qs = [SimpleNamespace(answer="A")] * 4
        prompts = [[i, 34] for i in range(4)]
        stage = [([99], "closed", 2)] * 4
        answers = [([1], "eos", 2), ([2], "eos", 2), ([3], "eos", 2), ([1], "cap", 24)]
        for cap in ca.PLANS:
            with patch.object(
                ca, "generate", side_effect=([stage] if cap else []) + [answers]
            ) as generate:
                rows = ca.attempt(engine, qs, prompts, cap)
            ending = generate.call_args.args[1]
            self.assertEqual(
                ending, [q + ([99] if cap else []) + ca.END for q in prompts]
            )
            self.assertEqual(
                [t["outcome"] for t in rows], ["right", "empty", "wrong", "cut"]
            )
            for r in rows:
                self.assertEqual(set(r), {"prefix", "tokens", "stop", "outcome"})
                self.assertEqual(r["prefix"], 2 if cap else 0)

    def test_changed_budget_or_incomplete_rejected(self):
        rows = [
            {
                "uid": q.uid,
                "arms": [
                    {"stop": "skip", "tokens": 1, "prefix": 0, "outcome": "empty"},
                    {"stop": "cap", "tokens": 2, "prefix": 192, "outcome": "right"},
                ],
            }
            for q in ca.questions()
        ]
        data = {"meta": {"v": 1}, "rows": rows}
        with patch.object(ca, "info", return_value={"v": 1}):
            self.assertIs(ca.valid(data), data)
            rows[0]["arms"][1]["prefix"] = 193
            with self.assertRaises(ValueError):
                ca.valid(data)
            with self.assertRaises(ValueError):
                ca.valid({"meta": data["meta"], "rows": []})
