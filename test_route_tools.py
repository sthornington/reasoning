import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import check_queue as watch
import route_tools as study
from inquiry import write


class ToolChecks(unittest.TestCase):
    def test_serial_actions_and_memory_guard(self):
        class Engine:
            def generate(self, prompts, budget):
                self.last = prompts
                return [(prompts[0], budget, True)]

        client = Engine()
        runner = study.Serial(client)
        with patch.object(study, "available", return_value=40 * study.GIB):
            self.assertEqual(
                runner.generate(["first", "second"], 24),
                [("first", 24, True), ("second", 24, True)],
            )
            self.assertEqual(client.last, ["second"])
        with (
            patch.object(study, "available", return_value=27 * study.GIB),
            self.assertRaises(RuntimeError),
        ):
            runner.generate(["extra"], 24)

    def test_stale_or_unsubstantiated_tool_runs_are_rejected(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(study, "OUT", Path(temp)),
            patch.object(study, "BASE", Path(temp) / study.GROUP),
        ):
            plan = {"snapshots": {k: k for k in study.MODES}}
            for k in study.MODES:
                d = {
                    "digest": k,
                    "rows": [
                        {
                            "uid": str(i),
                            "correct": True,
                            "facts": True,
                            "web": True,
                            "done": True,
                        }
                        for i in range(24)
                    ],
                }
                write(study.OUT / "teacher" / (k + ".json"), d)
                f = study.BASE / "weak" / (k + ".json")
                write(f, d)
            self.assertEqual(len(study.validated("weak", plan)), 3)
            for change in ({"web": False}, {"uid": "unknown"}, {"done": False}):
                failed = dict(d, rows=[dict(d["rows"][0], **change), *d["rows"][1:]])
                write(f, failed)
                with self.assertRaises(ValueError):
                    study.validated("weak", plan)

    def test_resume_after_plan_only(self):
        with TemporaryDirectory() as temp, patch.object(watch, "ROOT", Path(temp)):
            self.assertNotIn("route-tools", [x[0] for x in watch.jobs()])
            path = Path(temp) / "public" / study.GROUP / "plan.json"
            write(path, {"started": True})
            (unit,) = [x for x in watch.jobs() if x[0] == "route-tools"]
            self.assertIn("CUDA_VISIBLE_DEVICES=", unit[1])
            self.assertEqual(unit[2], path.with_name("complete.json"))

    def test_move_existing_controls_without_duplicate_gpu_jobs(self):
        from campaign import plan

        jobs = list(plan())
        keys = [j.key for j in jobs]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertLess(
            keys.index("mcp-stepfit_1917_weak"),
            keys.index("reasoning-guard-stepfit_1917_weak"),
        )
        self.assertLess(
            keys.index("reasoning-guard-stepfit_1917_weak"),
            keys.index("suffix-teacher-native"),
        )
        for fmt in ("BF16", "Q4_K_M"):
            job = jobs[keys.index(f"reason-gguf-stepfit_1917_weak-{fmt}-direct")]
            self.assertIn(jobs[keys.index("suffix-weak-Q4_K_M")].marker, job.requires)
