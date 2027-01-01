"""Independent checks on the packed export and its temporary-file lifecycle."""

import io
import json
from unittest import TestCase

import dense_three_stream_report as report
from skills_probe import digest

trial, fit = report.trial, report.fit
stream = fit.pack


class StreamTests(TestCase):
    def test_select_rows_and_column_runs(self):
        groups = [0, 1, 4, 6, 7]
        self.assertEqual(stream.runs(groups), [(0, 2), (4, 5), (6, 8)])
        for rows, n, unit in ((1, 10, 110), (17, 10, 110), (4, 10, 512)):
            parts = [
                [bytes([11 * r + i]) * unit for i in range(n)] for r in range(rows)
            ]
            data = b"".join(b"".join(blocks) for blocks in parts)
            expected = b"".join(blocks[i] for blocks in parts for i in groups)
            dest = io.BytesIO()
            stream.copy_tensor(
                io.BytesIO(data), len(data), (rows, unit, groups), dest.write
            )
            self.assertEqual(dest.getvalue(), expected)
            with self.assertRaises(ValueError):
                stream.copy_tensor(
                    io.BytesIO(data[:-1]), len(data), (rows, unit, groups), dest.write
                )

    def test_layout(self):
        before = stream.layout([])
        self.assertEqual([len(a) for a in before], list(fit.rank.SIZES))
        chosen = stream.layout([(0, 0), (1, 1), (12, 14)])
        self.assertEqual(sum(map(len, chosen)), 263)
        for ids in (
            [(0, 1), (0, 1)],
            [(13, 0)],
            [(1, 16)],
            [(0, j) for j in range(12)],
        ):
            with self.assertRaises(ValueError):
                stream.layout(ids)

    def test_identity_transfer(self):
        data = b"x" * (2**20 + 225)
        out = io.BytesIO()
        stream.copy_tensor(io.BytesIO(data), len(data), None, out.write)
        self.assertEqual(out.getvalue(), data)
        with self.assertRaises(ValueError):
            stream.copy_tensor(io.BytesIO(data), len(data) + 1, None, out.write)

    def test_recipe_cost(self):
        original = {
            "bytes": 10_000_000,
            "parameters": 40_000_000,
            "model": "x" * 64,
            "adapter": "y" * 64,
        }
        selected = [[0, 0], [1, 1]]
        ref = {
            "bytes": original["bytes"] - 2 * 929280 - 2048,
            "parameters": original["parameters"] - 2 * 2816 * 256 * 3 - 1024,
            "model": "m" * 64,
            "adapter": "a" * 64,
        }
        fit.validate(ref, original, selected)
        with self.assertRaises(ValueError):
            fit.validate(
                {**ref, "parameters": ref["parameters"] + 1}, original, selected
            )
        self.assertEqual(digest(selected), digest(json.loads(json.dumps(selected))))

    def test_queue_connections(self):
        self.assertEqual(5, len(set(report.milestones())))
        self.assertEqual(fit.head(fit.BASE), fit.head(fit.RESET))
        self.assertIsNone(trial.CURRENT.get())
        self.assertEqual(trial.pilot.stage().marker(fit.RESET), trial.pilot.READY)
        env = trial.experiment().evidence().Engine.generate.__globals__
        self.assertEqual(env["binary"](11), trial.runner.native(trial.TOOLS).EXE)
        for p in trial.PANELS:
            jobs = list(trial.jobs(p))
            self.assertEqual(len(jobs), 8)
            for i, j in enumerate(jobs):
                self.assertIn(fit.READY, j.requires)
                self.assertIn(trial.pilot.READY, j.requires)
                self.assertEqual(j.marker, trial.marker(p, fit.ORDER[i]))
                if p != trial.REPLAY:
                    self.assertIn(trial.masks.marker(p, fit.RESET), j.requires)
                if i:
                    self.assertIn(jobs[i - 1].marker, j.requires)
                self.assertEqual(j.command[-3:], (trial.SCRIPT.name, p, fit.ORDER[i]))
