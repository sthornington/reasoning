"""Guard the transfer, packed block bounds, runner policy and raw replay."""

import unittest
from unittest.mock import patch

import campaign
import rule_bridge as b
import rule_bridge_trial as trial


class Bridge(unittest.TestCase):
    def test_positions_are_inside_one_reduced_group(self):
        start = b.WIDTH - b.p.BLOCK
        rows = list(range(start, start + 24))
        self.assertEqual(b.p.spans(18, rows, b.WIDTH), slice(start, b.WIDTH))
        self.assertRaises(ValueError, b.p.spans, 19, [i + 256 for i in rows], b.WIDTH)
        self.assertRaises(ValueError, b.path, "absent")

    def test_only_width_and_parameter_checks_change(self):
        short, long = trial.sources()
        self.assertEqual(short.count("4864"), 2)
        for original, actual in ((trial.t.CPP, short), (trial.d.CPP, long)):
            self.assertIn("2386197504ULL", actual)
            self.assertEqual(
                actual.replace("4864", "6144").replace(
                    "2386197504ULL", "2692905984ULL"
                ),
                original.read_text(),
            )
        self.assertIn("i<4864 ", short)

    def test_queue_includes_unmodified_replay_and_calculations(self):
        plan = list(campaign.plan())
        self.assertEqual(plan.count(b.job()), 1)
        last = b.DONE
        for k in trial.FILES:
            job = trial.job(k)
            self.assertEqual(plan.count(job), 1)
            self.assertIn(last, job.requires)
            last = job.marker
        for label in b.TEST:
            for k in trial.LONG:
                job = trial.job(k, label)
                self.assertEqual(plan.count(job), 1)
                self.assertIn(last, job.requires)
        self.assertRaises(ValueError, trial.job, "matched", "train")
        self.assertRaises(ValueError, trial.job, "reversed", "Fifth")

    def test_gate_control_leaves_clue_rows_unchanged(self):
        import torch

        source = torch.eye(12)[:8]
        target = source.roll(2, 0)
        protect = torch.eye(12)[8:]
        w = torch.arange(48 * 12, dtype=torch.float64).reshape(48, 12) / 512
        result = b.solve(source, target, protect, w)
        self.assertEqual(tuple(result), b.METHODS)
        self.assertTrue(torch.equal(result["copy"], w))
        self.assertTrue(torch.equal(result["matched"][24:], result["reversed"][24:]))
        self.assertFalse(result["silent"][24:].count_nonzero())
        self.assertTrue(
            torch.equal(protect.double() @ result["matched"].T, protect.double() @ w.T)
        )
        before = b.diagnostic(source, target, w, result["copy"])
        after = b.diagnostic(source, target, w, result["matched"])
        wrong = b.diagnostic(source, target, w, result["reversed"])
        self.assertTrue(all(a < c for a, c in zip(after, before, strict=True)))
        self.assertGreater(wrong[0], after[0])
        self.assertEqual(wrong[1], after[1])
        self.assertRaises(ValueError, b.solve, source[:3], target[:3], protect, w)
        self.assertRaises(ValueError, b.solve, source, target, protect, w[:24])
        source[1, 1] = float("nan")
        self.assertRaises(ValueError, b.solve, source, target, protect, w)

    def test_restore_requires_same_answers(self):
        with (
            patch.object(trial.t, "validate"),
            patch.object(trial, "checked", return_value={"responses": "a" * 64}),
        ):
            trial.validate("restore", "direct", {"responses": "a" * 64}, {})
            self.assertRaises(
                ValueError,
                trial.validate,
                "restore",
                "direct",
                {"responses": "b" * 64},
                {},
            )

    def test_teacher_and_donor_are_separate(self):
        import rule_bridge_report as report

        result = report.comparison({0, 1, 2}, {0, 2, 3, 4}, {2, 3, 5}, {0, 1, 3, 6, 7})
        self.assertEqual(result[:3], [4, 2, 1])
        self.assertEqual(result[4:], [3, 1, 5, 2, 3, 1, 1])
        pending = report.comparison({0, 1}, {1, 2}, None, None)
        self.assertEqual(pending[4:], ["–"] * 7)

    def test_run_summaries_keep_budgets_and_rollback_distinct(self):
        from types import SimpleNamespace

        import rule_bridge_report as report

        result = {
            "errors": {
                k: {v: [1.0, 2.0, 3.0] for v in b.METHODS} for k in ("fit", *b.TEST)
            },
            "share": 0.1,
        }

        def check(k, panel="direct"):
            if panel == "direct":
                scores = {
                    p + suffix: ["correct"] * 144
                    for p in b.TEST
                    for suffix in ("", " extended")
                }
                scores.update({v: ["wrong"] * 24 for v in trial.trial.GUARDS})
            else:
                scores = ["correct"] * 144
            arm = {
                "tokens": 1,
                "seconds": 2,
                "state": 83072,
                "scores": scores,
                "lengths": [2] * 144,
            }
            return {
                "buffers": {"model": 200},
                "modes": {"00": arm, "10": arm},
                "work": [["closed", 4, 5]] * 144,
                "seconds": 5,
                "state": 83072,
            }

        with (
            patch.object(b, "DONE", SimpleNamespace(exists=lambda: True)),
            patch.object(b, "checked", return_value=result),
            patch.object(
                b, "read", return_value={"config": {"bytes": 1, "parameters": 2}}
            ),
            patch.object(report, "direct_donor", return_value={}),
            patch.object(report, "donor_scores", return_value=None),
            patch.object(report, "reference", return_value=None),
            patch.object(
                trial, "marker", return_value=SimpleNamespace(exists=lambda: True)
            ),
            patch.object(trial, "checked", side_effect=check),
        ):
            lines = report.report()
        self.assertEqual(sum("| Brief | raw static |" in v for v in lines), 3)
        self.assertEqual(sum("| 768 tokens | matched first |" in v for v in lines), 3)
        self.assertFalse(any("raw first" in v for v in lines))
        self.assertTrue(any("reproduced all replies" in v for v in lines))

    def test_generalization_uses_the_control_runtime(self):
        import rule_bridge_general as g

        plan = list(campaign.plan())
        for task in g.TASKS:
            raw = next(g.c.jobs(task, (g.RAW,)))
            for k in g.FILES:
                job = g.job(k, task)
                self.assertEqual(plan.count(job), 1)
                self.assertEqual(job.command[:-3], raw.command[:-3])
                self.assertIn(raw.marker, job.requires)
                self.assertIn(trial.marker(k), job.requires)
        self.assertRaises(ValueError, g.job, "raw", "fresh")
        self.assertRaises(ValueError, g.job, "matched", "unknown")

    def test_grounded_gains_count_only_full_search(self):
        import rule_bridge_general as g

        values = g.categories(
            "direct",
            {
                "first": {"tools": {1, 2}, "reading": {3}, "first": 20},
                "second": {
                    "minimal": {0, 1, 2},
                    "correct": {0, 1, 2, 3},
                    "reading": {4},
                },
            },
        )
        self.assertEqual(values["Search B"], (120, {0, 1, 2}))
        self.assertEqual(
            g.compare((8, {1, 2, 3}), (8, {0, 1, 2}), (8, {0, 2, 3, 4})),
            [8, 3, 4, 2, 1, 3, 2, 1, 1, 1],
        )
        self.assertRaises(ValueError, g.compare, (8, {0}), (12, set()), (12, set()))

    def test_interval_respects_name_groups_and_panels(self):
        from rule_bridge_report import contrast

        first = {i for i in range(0, 72, 6)}
        self.assertEqual(contrast([(set(), first)] * 3), [36, 0, 36, 0, "+36 to +36"])
        self.assertEqual(
            contrast([(first, set()), (set(), first), (set(), set())]),
            [12, 12, 12, 12, "+0 to +0"],
        )
        self.assertRaises(ValueError, contrast, [(set(), {72})] * 3)
        self.assertRaises(ValueError, contrast, [(set(), first)])
