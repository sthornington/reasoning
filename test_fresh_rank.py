"""A different test set with identical scoring and a fixed list of deployments."""

import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fresh_rank as f
from answer_reserve import Reply
from skills_probe import digest


class FrozenTest(unittest.TestCase):
    def test_unique_questions_and_games(self):
        qs, games = f.panel()
        self.assertEqual(digest((qs, games)), f.TASKS)
        self.assertEqual(
            [sum(q.domain == k for q in qs) for k in f.repeat.DOMAINS], [16] * 7
        )
        self.assertEqual(len({g[:2] for g in games}), 12)
        earlier, _ = f.repeat.panel()
        self.assertFalse(
            {q.prompt for q in qs} & {q.prompt for q in earlier + f.e.cases()}
        )
        self.assertRaises(ValueError, f.marker, "other")

    def test_order_and_dependencies(self):
        tasks = list(f.jobs())
        self.assertEqual(len({t.key for t in tasks}), 15)
        self.assertEqual(
            [j.command[-1] for j in tasks[:5]],
            [
                "inputs",
                "teacher",
                f.e.z.t.INTACT,
                f.names(24)["Individual fit"],
                f.names(24)["Matched block fit"],
            ],
        )
        for job in tasks[1:]:
            k = job.command[-1]
            self.assertIn(f.INPUTS, job.requires)
            self.assertIn(f.e.marker(k), job.requires)
            self.assertEqual(job.marker, f.marker(k))
            if k != "teacher":
                self.assertIn(f.marker("teacher"), job.requires)
            if k in f.d.t.FILES:
                self.assertIn(f.marker(f.e.z.t.INTACT), job.requires)
                self.assertIn(f.d.t.receipt(k), job.requires)
                if k in f.d.candidates(f.d.t.role(k)[0]):
                    self.assertIn(f.d.marker(k), job.requires)

    def test_cached_requests(self):
        prompts = f.live.pr.prompts(*f.panel())
        ids = [[i] for i in range(len(prompts))]
        sig = digest((prompts, ids))
        with patch.object(f, "PINNED", sig):
            self.assertEqual(len(f.validate({"digest": sig, "ids": ids})), 204)
            self.assertRaises(ValueError, f.validate, {"digest": sig, "ids": ids[::-1]})

    def test_score_new_tasks_only(self):
        qs, games = f.panel()
        ps = f.live.pr.prompts(qs, games)
        ids = [[i] for i in range(len(ps))]
        lookup = dict(zip(ps, ids, strict=True))
        cfg = {
            "role": "teacher",
            "mode": "ordinary",
            "batch": 24,
            "inputs": digest((ps, ids)),
            "cases": digest(qs),
            "layouts": digest((f.live.GAME, games)),
        }
        answers = {q.prompt: q.answer for q in qs[1:]}

        @contextmanager
        def runner(plan):
            yield lambda batch: [
                Reply(answers.get(q, "?"), 10, True, "native") for _, q in batch
            ]

        with TemporaryDirectory() as directory, patch.object(f.live, "runner", runner):
            file = Path(directory) / "result.json"
            f.live.run_plan(file, cfg, panel_inputs=(qs, games, lookup))
            with (
                patch.object(f, "marker", return_value=file),
                patch.object(f, "spec", return_value=cfg),
            ):
                result = f.checked("teacher")
            self.assertEqual(
                (result["answers"], len(result["pairs"]), len(result["wins"])),
                (111, 55, 0),
            )
            self.assertRaises(ValueError, f.repeat.summary, f.read(file), cfg)
