"""Fresh cases, equal budgets, score integrity and separation from training."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import reasoning_guard as g
import reasoning_guard_report as report
from cognition import games, puzzles
from width_study import SEEDS, read


class RetentionTests(unittest.TestCase):
    def test_original_weights_and_tied_head(self):
        from types import SimpleNamespace

        import torch

        text = torch.nn.Module()
        text.embed_tokens = torch.nn.Embedding(5, 2)
        model = SimpleNamespace(
            model=SimpleNamespace(language_model=text), lm_head=text.embed_tokens
        )
        engine = SimpleNamespace(model=model)
        fp = g.fingerprint(text)
        with patch.dict(g.ORIGINALS, {"student": (10, fp)}):
            self.assertEqual(g.original_id(engine, "student"), fp)
            model.lm_head = torch.nn.Linear(2, 5)
            with self.assertRaisesRegex(ValueError, "tied"):
                g.original_id(engine, "student")
            model.lm_head = text.embed_tokens
            with torch.no_grad():
                text.embed_tokens.weight[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "backbone"):
                g.original_id(engine, "student")

    def test_path_skips_no_predecessors(self):
        def case(hits):
            return {"direct": {"grid": (set(hits), 0), "game": (set(), 0)}}

        panels = {
            ("teacher", ""): case("abc"),
            ("student", ""): case("ad"),
            ("core", ""): case("ab"),
            ("iq_program_1917", ""): case("b"),
        }
        rows = report.ancestry(panels)
        self.assertIn("| First 3.22B export | direct | 2 | 2 | 1 | 1 | 1 | 0 |", rows)
        self.assertIn(
            "| 3.22B search training | direct | 1 | 1 | 2 | – | – | 0 |", rows
        )
        self.assertEqual(g.job("student").requires, (g.ROOT / "teacher/complete.json",))

    def test_cut_is_distinct_from_missing_final_text(self):
        rows = [
            {"uid": q.uid, "done": True, "correct": True, "pred": q.answer, "length": 1}
            for q in g.questions()
        ]
        rows[0].update(done=False, correct=False, pred="")
        rows[1].update(correct=False, pred=" ")
        rows[2].update(correct=False, pred="not a number")
        self.assertEqual(report.final_answers({"rows": rows}), (221, 0, 1, 1, 1, 224))

    def test_answer_shape_is_separate_from_accuracy(self):
        for q in g.questions():
            self.assertTrue(report.shaped(q, q.answer.upper()))
            self.assertFalse(report.shaped(q, q.answer + "."))
        examples = {q.domain: q for q in g.questions()}
        self.assertFalse(report.shaped(examples["order"], "Z"))
        self.assertFalse(report.shaped(examples["logic"], "Nobody"))
        self.assertTrue(report.shaped(examples["grid"], "-5"))
        self.assertTrue(report.shaped(examples["balance"], "999999"))

    def test_matched_and_unused(self):
        qs = g.questions()
        self.assertTrue({s[2] for s in puzzles()}.isdisjoint(q.prompt for q in qs))
        self.assertEqual(
            Counter(q.domain for q in qs),
            dict.fromkeys(report.TITLES.keys() - {"game"}, 32),
        )
        for a, b in zip(qs[::2], qs[1::2], strict=True):
            self.assertEqual(a.uid[:-1], b.uid[:-1])
            self.assertNotEqual(a.answer, b.answer)
        self.assertTrue(set(games()).isdisjoint(g.layouts()))
        self.assertEqual(len(set(g.layouts())), 24)

    def test_eight_disjoint_symmetries_change_one_output_cell(self):
        problems = list(g.grids())
        seen = set()
        for a, b in zip(problems[::2], problems[1::2], strict=True):
            a0 = a.prompt.splitlines()[-1].split()[0].replace("/", "")
            self.assertEqual(
                sum(x != y for x, y in zip(a.answer, b.answer, strict=True)), 1
            )
            seen.add(tuple(a0.index(c) for c in a.answer.replace("/", "")))
        self.assertEqual(len(seen), 8)

    def test_direct_vs_deliberating_independent_and_rechecked(self):
        class Recorder:
            def __init__(self):
                self.calls = []

            def generate(self, prompts, budget):
                self.calls.append((budget, len(prompts)))
                return [("unfinished", budget, False)] * len(prompts)

        engine = Recorder()
        with TemporaryDirectory() as tmp, patch.object(g, "ROOT", Path(tmp)):
            for mode, budget in g.MODES.items():
                engine.calls = []
                g.evaluate(engine, "teacher", "fp", mode)
                self.assertEqual(
                    sum(n for limit, n in engine.calls if limit == budget), 248
                )
                self.assertTrue(all(n <= 24 for _, n in engine.calls))
                record = read(Path(tmp) / "teacher" / (mode + ".json"))
                for k, hits, pairs, cut in report.outcomes(record, "fp", mode):
                    self.assertFalse(hits or pairs)
                    self.assertEqual(cut, 24 if k == "game" else 32)
                self.assertFalse(any(r["pred"] for r in record["rows"]))
                record["rows"][0]["correct"] = True
                with self.assertRaises(ValueError):
                    g.validate(record, "fp", mode)
                with self.assertRaises(ValueError):
                    g.evaluate(engine, "teacher", "other", mode)

    def test_all_jobs_present_and_unique(self):
        from campaign import plan

        p = list(plan())
        for name in ["teacher", *(m for s in SEEDS for m in g.models(s))]:
            self.assertEqual(p.count(g.job(name)), 1)

    def test_cap_and_feedback_integrity(self):
        class Source:
            def generate(self, prompts, budget):
                return [("D", 1, True)] * len(prompts)

        with (
            TemporaryDirectory() as tmp,
            patch.object(g, "ROOT", Path(tmp)),
            patch("builtins.print"),
        ):
            g.evaluate(Source(), "teacher", "fp", "direct")
            state = read(Path(tmp) / "teacher/direct.json")
            self.assertEqual(state["games"][0]["moves"], "D")
            state["rows"][0]["length"] = g.MODES["direct"] + 1
            with self.assertRaisesRegex(ValueError, "budget"):
                g.validate(state, "fp", "direct")
            state["rows"][0]["length"] = 1
            state["games"][0]["history"] = ""
            with self.assertRaisesRegex(ValueError, "Feedback"):
                g.validate(state, "fp", "direct")

    def test_teacher_relative_gains(self):
        def fake(direct, long):
            return {
                key: {k: (set(hits), "–") for k in report.TITLES}
                for key, hits in (("direct", direct), ("deliberating", long))
            }

        out = report.by_mode(
            {
                ("teacher", "120B"): fake("abc", "bcd"),
                ("student", "small"): fake("cd", "bd"),
            }
        )
        self.assertIn(
            "| Arithmetic | small | 2 | 2 | 1 | 1 | 1 | – | – | 1 | 1 | 1 |", out
        )
        self.assertIn("| Logic | 120B | 3 | 3 | 2 | 1 | 1 | – | – | 1 | – | – |", out)
        self.assertEqual(report.by_mode({("teacher", "120B"): {"direct": {}}}), [])
