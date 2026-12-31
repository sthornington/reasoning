from unittest import TestCase
from unittest.mock import patch

import dense_place_report as report
import dense_request_report as rr

run, test = report.run, rr.trial


class PairedTrials(TestCase):
    def test_private_cases_and_strict_replay(self):
        evaluator = run.experiment()
        self.assertIsNot(evaluator, run.boundary)
        self.assertIs(evaluator.cases, run.cases)
        self.assertIsNot(run.boundary.cases, evaluator.cases)
        self.assertEqual(evaluator.marker("wide-joint"), run.marker("wide-joint"))
        with self.assertRaises(ValueError):
            evaluator.marker("bogus")
        with patch.object(report.p.month, "prior", return_value=set()):
            rows = [
                [f"{q['gold']} {q['card']} {q['value'] / 10:.1f}", 9, True]
                for q in run.cases.cases()
            ]
            d = {
                "trials": {
                    o: {"rows": list(rows), "tokens": 9 * 144, "seconds": 1}
                    for o in run.t.e.ORDERS
                },
                "buffers": dict.fromkeys(("model", "adapter", "KV", "compute"), 1),
            }
            cfg = {"arm": "wide-restore"}
            hits = evaluator.validate(cfg, d, rows)[run.t.FIRST]
            self.assertEqual(len(hits["sweeps"]), 24)
            changes, lost = report.compare(
                "control", hits, hits, {"24": hits, "768": hits}
            )
            self.assertEqual(len(changes), 6)
            self.assertEqual(len(lost), 12)
            self.assertIn("| control | Conflict | 24 | 48 | 0 |", lost)
            with self.assertRaisesRegex(ValueError, "Physical replay"):
                evaluator.validate(cfg, d, rows[::-1])
            d["trials"][run.t.FIRST]["rows"].reverse()
            with self.assertRaisesRegex(ValueError, "Order changed"):
                evaluator.validate(cfg, d)

    def test_inputs_and_reopen_dependencies(self):
        jobs = list(run.jobs())
        self.assertEqual(len({s.key for s in jobs}), 20)
        self.assertEqual(jobs[-1].marker, run.marker(run.TEACHER))
        self.assertEqual(jobs[-1].command[-2:], (run.SCRIPT, run.TEACHER))
        for k in run.KEYS:
            reset = next(s for s in jobs if s.marker == run.marker(k + "-restore"))
            for a in run.RULES[:-1]:
                self.assertIn(run.marker(k + "-" + a), reset.requires)
        for s in jobs[1:-1]:
            self.assertEqual(s.command[:2], ("flock", ".local/gpu.lock"))
            self.assertIn(jobs[0].marker, s.requires)

    def test_restore_targets_joint(self):
        test_stage, broad = test.stages()
        self.assertIs(test_stage.checked, test.checked)
        self.assertIs(broad.action, test_stage)
        self.assertIsNot(broad, test.broad)
        for panel in (*test.t.PANELS, test.PLAY):
            jobs = list(test.jobs(panel))
            self.assertEqual(len({s.marker for s in jobs}), 8)
            for k, s in zip(test.f.FILES, jobs[-2:], strict=True):
                self.assertEqual(s.marker, test.marker(k, test.f.RESET, panel))
                baseline = (
                    test.broad.marker(k, test.joint)
                    if panel == test.PLAY
                    else test.action.marker(k, test.joint, panel)
                )
                self.assertIn(baseline, s.requires)
                for rule in test.f.RULES:
                    self.assertIn(test.marker(k, rule, panel), s.requires)
                self.assertEqual(s.command[:2], ("flock", ".local/gpu.lock"))
        with (
            patch.object(test, "layout", return_value=({"test": test.t.BOUND}, ())),
            patch.object(test.action.c, "load", return_value="responses"),
            patch.object(
                test.action, "checked", return_value=(None, "joint data", None)
            ) as original,
            patch.object(test.t, "validate") as verify,
        ):
            test.checked("peak-23", test.f.RESET, test.t.BOUND)
            original.assert_called_once_with("peak-23", "joint", test.t.BOUND)
            verify.assert_called_once_with(
                {"test": test.t.BOUND}, "responses", "joint data"
            )

    def test_tool_metrics_require_arguments(self):
        data = {}
        for name, questions in (
            ("first", test.t.e.g.t.task.panel()),
            ("second", test.t.e.g.panel()),
        ):
            rows = []
            for q in questions:
                required = rr.evidence.NEEDS[q["need"]]
                kind = required[0] if required else "answer"
                rows.append(
                    {
                        "uid": q["uid"],
                        "actions": [[kind, rr.evidence.keys(q).get(kind, ""), 1]],
                    }
                )
            data[name] = {"rows": rows}
        catalog = {"runs": {test.t.e.STATIC: {test.t.FIRST: {"data": data}}}}
        self.assertEqual(rr.calls(catalog), (144, 48, 0))
        for row in data["first"]["rows"]:
            row["actions"][0] = ["web", "wrong", 1]
        self.assertEqual(rr.calls(catalog), (72, 48, 24))
        data["first"]["rows"].reverse()
        with self.assertRaises(ValueError):
            rr.calls(catalog)
