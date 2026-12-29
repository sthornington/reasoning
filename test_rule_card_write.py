from unittest import TestCase
from unittest.mock import patch

import rule_card_live_report as report

live = report.live
w = live.w


class WriteTests(TestCase):
    def test_factors(self):
        import numpy as np

        x = np.eye(96, 101)
        head = np.random.default_rng(123).normal(size=(4, 17))
        a, b = w.factors(x, head, 2.3)
        self.assertTrue(np.allclose(head @ b, [2.3, 0, 0, 0]))
        response = x @ a * (1 + w.p.PENALTY)
        self.assertTrue(np.allclose(response[:, :2], (1 + w.p.labels()) / 2))
        self.assertTrue(np.allclose(response[:, 2], 0.5))
        self.assertTrue(
            np.allclose(
                head @ (b[:, None] * (x @ a[:, 0])),
                np.outer([2.3, 0, 0, 0], response[:, 0]) / (1 + w.p.PENALTY),
            )
        )

    def test_jobs(self):
        markers = set()
        for task in live.PANELS:
            back = live.job("restored", task)
            for k in live.ARMS:
                job = live.job(k, task)
                self.assertIn(w.DONE, job.requires)
                self.assertIn(live.original(task), job.requires)
                self.assertNotIn(job.marker, markers)
                markers.add(job.marker)
                self.assertEqual(job.marker in back.requires, k != "restored")
        self.assertRaises(ValueError, live.job, "none", "direct")
        self.assertRaises(ValueError, live.job, "restored", "other")
        self.assertRaises(ValueError, w.path, "restored")

    def test_command_and_completion(self):
        calls = [
            ("facts", "a"),
            ("facts", "wrong"),
            ("facts", "c"),
            ("web", "month"),
            ("facts", "e"),
            ("invalid", ""),
            ("cutoff", ""),
        ]
        needs = ["both", "catalog", "catalog", "web", "none", "none", "both"]
        prompts = [
            {
                "name": chr(97 + i),
                "condition": i,
                "above": False,
                "uid": i,
                "need": need,
            }
            for i, need in enumerate(needs)
        ]
        rows = [
            {"uid": i, "actions": [[cmd, arg, 1]]} for i, (cmd, arg) in enumerate(calls)
        ]
        ids = [(q["name"], q["condition"], False) for q in prompts]
        winners = {ids[0], ids[3]}
        actual = report.counts(prompts, rows, winners)
        for name, indices in {
            "legal": [0, 1, 2],
            "correct": [0, 2],
            "database": [0],
            "web": [3],
            "unneeded": [4],
            "malformed": [5, 6],
            "missing": [0, 1, 2, 6],
            "absent": [3, 4, 5],
        }.items():
            self.assertEqual(actual[name], {ids[i] for i in indices})
        self.assertRaises(ValueError, report.counts, prompts, rows, winners | {ids[1]})
        self.assertRaises(ValueError, report.counts, prompts, rows[::-1], winners)
        self.assertRaises(ValueError, report.counts, prompts, rows[:-1], winners)

    def test_rollback(self):
        baseline = {k: {"rows": [1, 2]} for k in ("first", "second")}
        d = {**baseline, "buffers": {"model": 2, "KV": 1, "compute": 1}}
        with (
            patch.object(live, "read", return_value={"data": baseline}),
            patch.object(live.c, "score", return_value=42),
        ):
            self.assertEqual(live.results("direct", d, {"adapter": None}), 42)
            self.assertRaises(
                ValueError,
                live.results,
                "direct",
                {**d, "first": {"rows": [1, 3]}},
                {"adapter": None},
            )
            self.assertRaises(
                ValueError, live.results, "direct", d, {"adapter": "active"}
            )

    def test_paired_shift(self):
        import rule_card_path as p

        rows = []
        for i, shift in enumerate((5, 2, 3, 1)):
            old = [1488, -4, -4]
            new = [19267 if shift > 4 else 1488, shift - 4, shift - 4]
            rows.append([i, 100, 0.1, *old, *new, *old, *new])
        raw = {"top": [1488] * 4, "lengths": [100] * 4}
        p.validate(rows, raw)
        self.assertEqual(p.summarize(rows, 1), (2, 1, 0, -0.5, 3.5, 1.5, 1))
        self.assertRaises(ValueError, p.summarize, rows[:-1], 1)
        rows[0][6] = 1488
        self.assertRaises(ValueError, p.validate, rows, raw)
        for arm in p.ARMS:
            for task in live.PANELS:
                self.assertIn(live.marker("restored", task), p.job(arm).requires)

    def test_final_site(self):
        import rule_card_path as p

        self.assertIn(p.marker("write4"), w.job(late=True).requires)
        self.assertNotEqual(w.job().marker, w.job(late=True).marker)
        self.assertEqual(w.LATE, {"late-" + k: v for k, v in w.POLICIES.items()})
        for task in live.PANELS:
            back = live.job("late-restored", task)
            for k in live.LATE:
                job = live.job(k, task)
                self.assertIn(w.LATE_DONE, job.requires)
                self.assertNotIn(w.DONE, job.requires)
                self.assertEqual(job.marker in back.requires, k != "late-restored")
                self.assertNotEqual(
                    job.marker, live.marker(k.removeprefix("late-"), task)
                )

    def test_unaided(self):
        import rule_card_fresh as fresh

        for key in fresh.ARMS:
            job = fresh.job(key)
            self.assertIn(w.LATE_DONE, job.requires)
            self.assertIn(live.t.marker(w.BASE, "fresh"), job.requires)
            for panel in live.PANELS:
                self.assertIn(live.marker("late-restored", panel), job.requires)
        self.assertRaises(ValueError, fresh.job, "write4")
        self.assertRaises(ValueError, fresh.job, "late-restored")
