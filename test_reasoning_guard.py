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
