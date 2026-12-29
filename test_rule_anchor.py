from unittest import TestCase
from unittest.mock import patch

import rule_anchor as a
import rule_anchor_report as report
import rule_anchor_trial as t


class Anchors(TestCase):
    def test_database_openings_keep_wrong_key_and_early_answer_separate(self):
        from rule_narrow_report import database_calls

        actions = [
            ("facts", "right"),
            ("facts", "wrong"),
            ("web", "w"),
            ("answer", "a"),
            ("invalid", ""),
            ("cutoff", ""),
            ("web", "w"),
            ("facts", "right"),
        ]
        qs = [
            {"uid": i, "need": need}
            for i, need in enumerate(["both", *["catalog"] * 5, "web", "read"])
        ]
        rows = [{"uid": i, "actions": [a]} for i, a in enumerate(actions)]
        data = {"first": {"rows": rows[:3]}, "second": {"rows": rows[3:]}}
        inputs = [(qs[:3], None, None), (qs[3:], None, None)]

        def score(q, *_):
            return {"first": q["uid"] == 0, "minimal": False}

        with patch("rule_anchor_errors.e.score", side_effect=score) as checked:
            self.assertEqual(database_calls(inputs, data), [1, 1, 1, 1, 1, 1, 0])
            self.assertEqual(checked.call_count, 6)
            rows[1]["uid"] = 0
            self.assertRaises(ValueError, database_calls, inputs, data)

    def test_different_phrasings_share_a_topic(self):
        import rule_joint_report

        groups = [{1, 2}, {3, 4}]
        goal = {"Search": (4, {1, 2, 3})}
        prior = {"Search": (4, {3})}
        edited = {"Search": (4, {1, 2, 4})}
        with patch.object(rule_joint_report, "families", return_value=groups):
            rows = report.by_topic(
                "direct", "plain", "intact", goal, prior, edited, ["Search"]
            )
        self.assertEqual(
            rows,
            [
                "| direct | plain | intact | Search | All | 3 | 1 | 1 | 0 | 1 | 1 |",
                "| direct | plain | intact | Search | Teacher | 2 | 1 | 1 | 1 | 0 | 1 |",
            ],
        )
        self.assertFalse(
            report.by_topic("fresh", "x", "y", goal, prior, edited, ["Search"])
        )

    def test_kept_requires_same_teacher_decision(self):
        goal = {"games": (5, {0, 1, 2})}
        prior = {"games": (5, {1, 2, 3})}
        edited = {"games": (5, {0, 2, 4})}
        rows = report.contrasts(
            "fresh", "during", "plain", goal, prior, edited, ("games",)
        )
        self.assertEqual(
            rows,
            [
                "| fresh | during | plain | games | 5 | 3 | 3 | 2 | 2 | 3 | 2 | 1 | 1 | 1 |"
            ],
        )

    def test_protected_and_reserved_are_reported_separately(self):
        rec = {"bytes": 1500000, "predictions": [[100, i, 10, 20] for i in range(8)]}
        meta = {"data": {"errors": [[1e-6, 2e-6]], "positions": 100}}
        base = {"parameters": 3000000000, "bytes": 1900000000}
        with (
            patch.object(a, "DONE"),
            patch.object(t.gain, "DONE") as gain_done,
            patch.object(a, "checked", return_value=dict.fromkeys(a.ARMS, rec)),
            patch.object(report, "read", return_value=meta),
            patch.object(a.m.layer_trial, "file_info", return_value=(None, base)),
        ):
            gain_done.exists.return_value = False
            rows = report.study()
        self.assertIn(
            "| during | protected | arithmetic | 200 | 1 | 0.50% | 0.10000 | 0.20000 |",
            rows,
        )
        self.assertIn(
            "| during | reserved | ordering | 200 | 13 | 6.50% | 0.10000 | 0.20000 |",
            rows,
        )

    def test_complete_causal_prefix(self):
        rows = [([1, 7], [4, 2]), ([1, 7], [5, 2]), ([1, 7, 4], [5, 2])]
        self.assertEqual(a.unique(rows), [(0, 0), (0, 1), (0, 2), (1, 2), (2, 3)])
        self.assertRaises(ValueError, a.unique, [([1, 7], [1, 2, 3])])

    def test_null_and_shuffled(self):
        import torch

        x = torch.tensor([[1.0, 2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]])
        q, errors = a.basis(x)
        self.assertLess(max(errors), 1e-5)
        y = torch.tensor([[1.0, 2.0, 4.0, -2.0, -5.0]])
        z = a.project(y, q)
        self.assertLess(float((z @ x.T).abs().max()), 1e-5)
        self.assertTrue(torch.equal(y[:, 2:], z[:, 2:]))
        self.assertGreater(float((a.project(y, q.flip(0)) @ x.T).abs().max()), 1)
        self.assertRaises(ValueError, a.project, y, q.T)
        self.assertRaises(ValueError, a.basis, x.T)

    def test_projection_at_each_update(self):
        from contextlib import nullcontext

        import torch

        def objective(_engine, _batch, _reason):
            return sum(
                (u - 3).square().mean() + b.square().mean() for u, b in params[0]
            )

        params = []
        calls = []
        # Bind the actual initializer before mocking to preserve random initialization.
        real = a.fit.init

        def init(sites):
            values = real(sites, width=16, height=12, device="cpu")
            params.append(values)
            return values

        basis = [torch.eye(16)[:, :2]] * 4

        def constrain(items):
            a.constrain(basis)(items)
            calls.append(float(sum(u[:, :2].abs().sum().detach() for u, b in items)))

        with (
            patch.object(a.fit, "PARAMETERS", 64 * 28),
            patch.object(a.fit, "init", init),
            patch.object(a.fit, "group_loss", objective),
            patch.object(a.fit, "attach", return_value=nullcontext()),
        ):
            factors, losses = a.fit.train(
                None, [1, 2, 3, 4], [(None, None)] * 3, constrain=constrain
            )
        self.assertEqual(len(factors), 4)
        self.assertEqual(len(losses), 3)
        self.assertEqual(calls, [0.0, 0.0, 0.0, 0.0])

    def test_corrupt_records(self):
        self.assertRaises(ValueError, a.validate, {}, [], 0)
        before = [([3, 4], [1.0, 2.0])] * 8
        after = [([1, 4], [0.0, 1.0])] * 8
        self.assertEqual(a.comparison(before, after), [[2, 1, 3.0, 1.0]] * 8)
        self.assertRaises(ValueError, a.comparison, before[:-1], after)
        self.assertRaises(ValueError, a.comparison, before, after[1:])

    def test_native_replay_requirements(self):
        jobs = list(t.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 16)
        self.assertEqual(jobs[0].marker, a.DONE)
        for job in jobs[1:]:
            self.assertIn(a.DONE, job.requires)
            arm, panel = job.command[-2:]
            if panel == "fresh":
                self.assertIn(t.marker(t.RESET, "year"), job.requires)
                if arm != t.RESET:
                    self.assertIn(t.marker(t.RESET, panel), job.requires)
            elif arm == t.RESET:
                for name in a.ARMS:
                    self.assertIn(t.marker(name, panel), job.requires)
        self.assertRaises(ValueError, t.marker, t.RESET, "locked")
        self.assertRaises(ValueError, t.marker, "candidate", "fresh")
        self.assertRaises(ValueError, t.marker, "during", "unregistered")
        for key in a.ARMS:
            item = t.job(key, "locked")
            self.assertIn(t.holdout.marker(t.holdout.TEACHER), item.requires)
            self.assertIn(t.holdout.marker(t.holdout.INTACT), item.requires)
