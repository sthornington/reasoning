"""Recovery for CPU checks must not depend on the GPU job producing output."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import bit_cpu as b
import check_queue as q
from memory_watch import GIB


class QueueTests(unittest.TestCase):
    def test_report_slot_excludes_concurrent_and_low_memory_builds(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(q, "REPORT_LOCK", Path(tmp) / "teacher-pages.lock"),
            patch("memory_watch.available", return_value=26 * GIB) as available,
        ):
            with q.report_slot() as ready:
                self.assertTrue(ready)
                with q.report_slot() as concurrent:
                    self.assertFalse(concurrent)
            available.return_value = 26 * GIB - 1
            with q.report_slot() as ready:
                self.assertFalse(ready)

    def test_dispatch_still_recorded_when_teacher_owns_memory(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(q, "STATE", Path(tmp) / "queue.json"),
            patch.object(q, "REPORT_LOCK", Path(tmp) / "teacher-pages.lock"),
            patch.object(q, "inspect", return_value={"running": ["campaign"]}),
            patch("memory_watch.available", return_value=25 * GIB) as available,
            patch.object(q.subprocess, "run") as runner,
        ):
            q.main(None)
            self.assertEqual(json.loads(q.STATE.read_text()), {"running": ["campaign"]})
            runner.assert_not_called()
            available.return_value = 30 * GIB
            runner.return_value.returncode = 0
            q.main(None)
            self.assertEqual(
                [call.args[0][-1] for call in runner.call_args_list],
                ["interaction_refresh.py", "publish.py"],
            )

    def test_partial_becomes_final_during_scan(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            partial = root / "request.partial"
            final = root / "request.json"
            partial.write_text("complete")
            os.utime(partial, (100, 100))
            (root / "queue.json").write_text("ignore")
            (root / "empty.log").touch()

            def scan(*_args):
                yield partial
                partial.replace(final)
                yield partial
                yield root / "empty.log"
                yield root / "queue.json"

            with patch.object(q, "ROOT", root), patch.object(Path, "rglob", scan):
                self.assertEqual(q.observe(400), 5)
            self.assertEqual(q.recent_time([partial, final]), 100)
            self.assertEqual(q.recent_time([partial], default=7), 7)

    def test_wait_for_all_weights_then_resume_first_missing(self):
        with TemporaryDirectory() as root:
            directory = Path(root)
            with (
                patch.object(b, "BASE", directory),
                patch.object(b, "INPUT", directory / "tokens.json"),
                patch.object(b.residual, "DONE", directory / "residual.json"),
                patch.object(b.d.order, "ROOT", directory),
                patch.object(b.d.b, "FOLDER", directory / "portable"),
                patch.object(b.d.response, "MARKER", directory / "response.json"),
            ):
                self.assertEqual(list(q.precision_workers()), [])
                b.INPUT.write_text("ok")
                self.assertEqual(list(q.precision_workers()), [])
                b.d.order.job().marker.write_text("ok")
                (worker,) = q.precision_workers()
                self.assertEqual(worker[0], "cpu-order")
                self.assertIn("--setenv=CUDA_VISIBLE_DEVICES=", worker[1])
                self.assertIn("--ordered", worker[1])
                for part in b.PARTS:
                    for arm in b.d.SORTED:
                        b.path(arm, part).write_text("ok")
                self.assertEqual(list(q.precision_workers()), [])
                b.d.response.MARKER.write_text("ok")
                (task,) = q.precision_workers()
                self.assertEqual(task[0], "cpu-selection")
                self.assertIn("--selected", task[1])
                self.assertEqual(task[2], b.path("order-contrast", "repeat"))

    def test_memory_and_stale_progress(self):
        with TemporaryDirectory() as root:
            pending = Path(root) / "order.json"
            command = [
                "--setenv=CUDA_VISIBLE_DEVICES=",
                "python3",
                "bit_cpu.py",
                "--ordered",
            ]
            jobs = [("cpu-order", command, pending), ("cpu-bit", command, pending)]
            with (
                patch.object(q, "ROOT", Path(root)),
                patch.object(q, "jobs", return_value=jobs),
                patch.object(q, "gpu_busy", return_value=True),
                patch.object(q, "observe", return_value=0),
                patch.object(q, "active", return_value=False) as active,
                patch.object(q.subprocess, "run") as runner,
                patch("memory_watch.available", return_value=26 * GIB) as memory,
            ):
                self.assertFalse(q.inspect(1600, {})["started"])
                runner.assert_not_called()
                memory.return_value = 28 * GIB
                runner.return_value.returncode = 0
                result = q.inspect(1600, {})
                self.assertEqual(result["started"], ["cpu-order"])
                runner.assert_called_once()
                active.return_value = True
                partial = pending.with_suffix(".partial")
                partial.write_text("ok")
                os.utime(partial, (100, 100))
                self.assertIn(
                    "cpu-order has no recent responses",
                    q.inspect(1600, result)["review"],
                )
                runner.assert_called_once()
