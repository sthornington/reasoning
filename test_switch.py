"""Check that only the joint inference of request and test satisfies the button assay."""

import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import switch_edit as e
import switch_study as s
from switch_report import outcomes


class ButtonTests(unittest.TestCase):
    def test_panel(self):
        from cognition import games
        from reasoning_guard import layouts, questions

        triples = {"".join(sorted(x[0])) for x in [*games(), *layouts()]}
        prompts = {q.prompt for q in questions()}
        for split in s.SPLITS:
            panel = s.panel(split)
            self.assertEqual(len(panel), 144)
            self.assertEqual(len({q.uid for q in panel}), 144)
            self.assertEqual(sum(q.gold == q.a for q in panel[::6]), 12)
            for i, q in enumerate(panel):
                self.assertNotIn(q.prompt, prompts)
                prompts.add(q.prompt)
                names = {q.a, q.b, q.anchor}
                key = "".join(sorted(names))
                if i % 6 == 0:
                    self.assertNotIn(key, triples)
                    triples.add(key)
                lamps = {
                    y: x
                    for x, y in re.findall(
                        r"(?:Trying|Test) ([A-Z]) .*?lamp ([123])", q.prompt
                    )
                }
                self.assertEqual(len(lamps), 2)
                unseen = (names - set(lamps.values())).pop()
                target = re.findall(r"lamp ([123])", q.prompt)[-1]
                self.assertEqual(lamps.get(target, unseen), q.gold)
                self.assertEqual(q.anchor == q.gold, i % 6 >= 4)
            answers = [{"answer": q.gold, "done": True, "uid": q.uid} for q in panel]
            self.assertEqual(outcomes(answers, split)[0], [144, 48, 48, 48, 24, 0])
            for q, r in zip(panel, answers, strict=True):
                if q.gold != q.anchor:
                    r["answer"] = q.observed
            self.assertEqual(outcomes(answers, split)[0], [96, 48, 0, 48, 0, 0])

    def test_interaction_and_assignment(self):
        z = torch.tensor([9.0, 7.0, 5.0, 3.0, 1.0, 2.0])
        a, b = e.components(z)
        self.assertEqual(a.item(), 0)
        self.assertEqual(b.item(), 1.5)
        result = [
            {"answer": q.gold, "uid": q.uid, "done": True} for q in s.panel("fit")
        ]
        self.assertTrue(e.desired(result).abs().eq(e.TARGET).all())
        for q, r in zip(s.panel("fit"), result, strict=True):
            r["answer"] = q.observed
        self.assertTrue(e.desired(result).eq(0).all())
        with self.assertRaises(ValueError):
            e.desired(result[::-1])
        generator = torch.Generator().manual_seed(1541)
        margins = torch.randn(144, generator=generator, dtype=torch.float64)
        dx = torch.randn(
            144, e.DEPTH * e.HEADS, generator=generator, dtype=torch.float64
        )
        targets = {
            k: torch.randn(s.N, generator=generator, dtype=torch.float64)
            for k in ("long", "direct", "key")
        }
        sites, plans = e.solve(margins, dx, targets)
        self.assertEqual(set(plans), set(s.ARMS))
        for plan in plans.values():
            self.assertAlmostEqual(
                float((e.gains(plan, "cpu") - 1).norm()), e.RADIUS, places=5
            )
        self.assertEqual(e.solve(margins, dx, targets, sites)[1], plans)
        targets["key"] = targets["direct"]
        same = e.solve(margins, dx, targets, sites)[1]
        self.assertEqual(same["direct"], same["key"])
        self.assertEqual(same["long"], plans["long"])

    def test_teacher_reuse_and_corruption(self):
        class Fake:
            thinking = False

            def generate(self, prompts, limit):
                if limit != s.MODES["deliberating" if self.thinking else "direct"]:
                    raise ValueError
                return [("A", 1, True) for _ in prompts]

        engine = Fake()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(s, "ROOT", Path(tmp)),
            patch("switch_sequence.run"),
            patch("builtins.print"),
        ):
            s.teacher(engine)
            self.assertFalse(engine.thinking)
            path = s.path("teacher", "fit", "direct")
            dat = s.read(path)
            self.assertEqual(len(dat["rows"]), 144)
            with patch.object(engine, "generate", side_effect=AssertionError):
                s.teacher(engine)
            dat["rows"][0]["tokens"] = 25
            s.write(path, dat)
            with self.assertRaises(ValueError):
                s.teacher(engine)
            self.assertFalse(engine.thinking)

    def test_three_calls_and_separators_are_not_exact(self):
        import switch_sequence as seq

        answers = [
            ("A → C → B", 7, True),
            ("A", 1, True),
            ("C", 1, True),
            ("B", 1, True),
        ]
        self.assertEqual(seq.score("ACB", answers), ("separators", True))
        answers[0] = ("ABC", 1, True)
        self.assertEqual(seq.score("ACB", answers), ("permutation", True))
        answers[0] = ("ACB.", 1, True)
        self.assertEqual(seq.score("ACB", answers), ("other", True))
        answers[0] = ("", 24, False)
        self.assertEqual(seq.score("ACB", answers), ("cut", True))
        answers[0] = ("ACB", 1, True)
        answers[2] = ("C.", 1, True)
        self.assertEqual(seq.score("ACB", answers), ("exact", False))
        answers[1] = ("A", 25, True)
        with self.assertRaises(ValueError):
            seq.score("ACB", answers)

    def test_replay_is_independent(self):
        import switch_sequence as seq

        class Dummy:
            thinking = False
            n = 0

            def generate(self, batch, cap):
                self.n += 1
                return [(value, 2, True) for value in batch]

        engine = Dummy()
        items = [
            ("ABC", "A,B,C", ["A", "B", "C"], False),
            ("ABC", "ABC", ["A", "C", "C"], True),
        ]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(seq, "ROOT", Path(folder)),
            patch.object(seq, "cases", return_value=items),
        ):
            counts = seq.run(engine, "stub", "id")
            self.assertEqual(
                [counts[k] for k in ("exact", "separators", "split", "gained", "lost")],
                [1] * 5,
            )
            self.assertEqual(seq.run(engine, "stub", "id"), counts)
            self.assertEqual(engine.n, 4)
            with self.assertRaises(ValueError):
                seq.run(engine, "stub", "other")

    def test_actual_schedule(self):
        from campaign import plan
        from policy_public import job
        from reasoning_guard import job as guard

        jobs = list(plan())
        self.assertEqual(len(jobs), len({j.marker for j in jobs}))
        for seed in s.SEEDS:
            for j in s.jobs(seed):
                self.assertIn(j, jobs)
            for arm in s.ARMS:
                name = s.edited(seed, arm)
                for j in (job(name), guard(name)):
                    self.assertIn(s.ROOT / name / "complete.json", j.requires)
                    self.assertEqual(jobs.count(j), 1)
