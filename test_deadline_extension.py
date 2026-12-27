"""Test budget re-scoring and resume with no working text or answers on disk."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import deadline_extension as d
from width_study import read


class Extensions(unittest.TestCase):
    def test_resume_and_order(self):
        qs = d.questions()
        lookup = {q.prompt: (q.answer, i) for i, q in enumerate(qs)}
        batches = []

        def fake(prompts, limit):
            self.assertEqual(limit, d.LIMIT)
            batches.append(len(prompts))
            answers = []
            for _, p in prompts:
                ans, i = lookup[p]
                answers.append(
                    (ans, 767 if i < 2 else 768, True) if i < 6 else ("", limit, False)
                )
            return answers

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.partial"
            plan = {"role": "core", "batch": 12}
            data = d.collect(plan, path, fake)
            self.assertEqual(len(d.at(data["rows"], 768)), 1)
            self.assertEqual(len(d.at(data["rows"], 1024)), 3)
            self.assertEqual(sum(batches), 224)
            self.assertNotIn("pred", path.read_text())
            d.collect(plan, path, fake)
            self.assertEqual(sum(batches), 224)
            state = read(path)
            state["rows"][1]["tokens"] += 1
            with self.assertRaises(ValueError):
                d.check(state, plan)
            state["rows"] = state["rows"][:12]
            state["checksum"] = d.digest((plan, state["rows"]))
            d.write(path, state)
            d.collect(plan, path, fake)
            self.assertEqual(sum(batches), 436)
            with self.assertRaises(ValueError):
                d.collect({"role": "teacher", "batch": 24}, path, fake)

    def test_teacher_accounting(self):
        with TemporaryDirectory() as tmp:
            plan = {"role": "teacher", "batch": 24}
            data = d.collect(
                plan,
                Path(tmp) / "teacher.partial",
                lambda ps, cap: [("", 768, True)] * len(ps),
            )
            self.assertTrue(all(r["tokens"] == 768 for r in data["rows"]))
            self.assertFalse(d.at(data["rows"], d.LIMIT))

    def test_job_dependencies(self):
        tasks = list(d.jobs())
        self.assertEqual(len(tasks), 5)
        for task in tasks[1:]:
            self.assertIn(tasks[0].marker, task.requires)
        self.assertIn(d.previous("small"), tasks[-1].requires)
