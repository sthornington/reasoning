"""Replays must preserve project identity, reversals, and the deployment contract."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import check_queue as watch
import portable_edits as run
import portable_edits_report as report
from condition_report import score, winner_pairs
from condition_study import panel, protocol
from inquiry import write


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.meta = {
            "weights": {"sha256": "file", "parameters": 7, "bytes": 11},
            "protocol": protocol("test"),
            "slots": 1,
            "threads": 4,
        }
        self.rows = [
            {"uid": q.uid, "text": q.gold, "done": True, "tokens": 2, "seconds": 0.25}
            for q in panel("test")
        ]
        self.run = {
            "rows": self.rows,
            "mode": "direct",
            "model": "file",
            "spec": self.meta,
            "protocol": self.meta["protocol"],
            "peak_kib": 2**20,
        }
        patched = patch.object(run, "spec", return_value=self.meta)
        patched.start()
        self.addCleanup(patched.stop)

    def test_unmatched_or_incomplete(self):
        self.assertIs(run.validate(self.run, "joint"), self.rows)
        for changes in [
            {"spec": dict(self.meta, threads=2)},
            {"model": "other"},
            {"peak_kib": 0},
            {"rows": self.rows[::-1]},
            {"rows": self.rows[:-1]},
        ]:
            with self.subTest(keys=changes.keys()), self.assertRaises(ValueError):
                run.validate(dict(self.run, **changes), "joint")
        partial = dict(self.run, rows=self.rows[:16])
        del partial["peak_kib"]
        self.assertEqual(len(run.validate(partial, "joint", True)), 16)
        for change in (
            {"seconds": float("inf")},
            {"tokens": 0},
            {"tokens": 17},
            {"done": False},
        ):
            with self.subTest(keys=change.keys()), self.assertRaises(ValueError):
                run.validate(
                    dict(self.run, rows=[dict(self.rows[0], **change)]), "joint", True
                )

    def test_reversals_and_project_resampling(self):
        solved = score(self.rows)[3]
        self.assertEqual(len(winner_pairs("test", self.rows)[0]), 96)
        for q, r in zip(panel("test"), self.rows, strict=True):
            if q.role == "read":
                r["text"] = ""
        missing = score(self.rows)[3]
        self.assertEqual(len(winner_pairs("test", self.rows)[0]), 48)
        self.assertEqual(
            report.difference(missing, solved), (96, 0, "-25.00", "-25.00 to -25.00")
        )

    def test_report_excludes_partial_and_raw_records(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(run, "BASE", Path(tmp)),
            patch.object(report, "BASE", Path(tmp)),
            patch.object(report, "COMPLETE", Path(tmp) / "complete.json"),
            patch.object(report, "file", return_value=Path(tmp) / "absent"),
        ):
            out = run.folder("joint")
            out.mkdir()
            self.rows[0]["text"] = "PRIVATE_ANSWER"
            write(out / "answers.partial", dict(self.run, rows=self.rows[:16]))
            text = "\n".join(report.results())
            self.assertIn("16/384", text)
            self.assertNotIn("PRIVATE_ANSWER", text)
            self.assertNotIn("Peak GiB", text)
            write(out / "complete.json", self.run)
            text = "\n".join(report.results())
            self.assertIn("383 | 23", text)
            self.assertIn("Peak GiB", text)
            self.assertNotIn("PRIVATE_ANSWER", text)
            run.folder("path").mkdir()
            write(run.folder("path") / "complete.json", self.run)
            with self.assertRaises(ValueError):
                report.results()

    def test_watchdog_uses_latest_model(self):
        with TemporaryDirectory() as tmp, patch.object(watch, "ROOT", Path(tmp)):
            self.assertFalse(any(t[0] == "portable-edits" for t in watch.jobs()))
            base = Path(tmp) / "policy/condition/cpu-edits"
            for arm, tm in [("joint", 1), ("path", 2000)]:
                p = base / f"compact_1917_{arm}" / "answers.partial"
                p.parent.mkdir(parents=True)
                p.write_text("partial")
                os.utime(p, (tm, tm))
            (task,) = [t for t in watch.jobs() if t[0] == "portable-edits"]
            self.assertIn("CUDA_VISIBLE_DEVICES=", task[1])
            self.assertEqual(task[2], base / "complete.json")
            with (
                patch.object(watch, "jobs", return_value=[task]),
                patch.object(watch, "gpu_busy", return_value=True),
                patch.object(watch, "active", return_value=True),
                patch.object(watch.subprocess, "run") as start,
            ):
                self.assertEqual(watch.inspect(2001, {})["review"], [])
                self.assertIn(
                    "no recent CPU evidence responses",
                    watch.inspect(3201, {})["review"],
                )
                start.assert_not_called()
