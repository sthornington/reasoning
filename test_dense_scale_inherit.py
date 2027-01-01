import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

import dense_scale_inherit_report as r
import dense_scale_verdict_fresh_report as fresh
from dense_scale_inherit_report import t, trial


class NestedTransfer(unittest.TestCase):
    def test_nested_groups(self):
        keep = {t.BASE: [*range(12), 20], t.d.SOURCE: list(range(21))}
        masks = [{"keep": keep} for _ in range(23)]
        order = t.coordinates(masks)
        weights = np.arange(21 * t.pack.f.BLOCK * 4).reshape(-1, 4)
        actual = t.subset(weights, order)
        np.testing.assert_array_equal(
            actual[-t.pack.f.BLOCK :], weights[-t.pack.f.BLOCK :]
        )
        keep[t.BASE][-1] = 22
        with self.assertRaises(ValueError):
            t.coordinates(masks)
        with self.assertRaises(ValueError):
            t.subset(weights, [0] * 13)

    def test_prior_in_null_space(self):
        rng = np.random.default_rng(295)
        x = rng.normal(size=(10, 26))
        lock = np.eye(26)[:4]
        y = rng.normal(size=(10, 4))
        sliced = rng.normal(size=(26, 4))
        results, (rank, ridge, err) = t.fit(x, lock, y, sliced, 2)
        self.assertEqual(rank, 4)
        self.assertLess(err, 1e-8)
        design = x[:, 4:]
        for m, prior in (
            (t.BLANK, np.zeros_like(sliced)),
            (t.MATCH, sliced),
            (t.SHIFT, np.roll(sliced, 12, axis=0)),
        ):
            fitted = results[m]
            direct = np.linalg.solve(
                design.T @ design + ridge * np.eye(22), design.T @ y + ridge * prior[4:]
            )
            np.testing.assert_allclose(fitted[4:], direct, atol=1e-10)
            np.testing.assert_allclose(fitted[:4], 0, atol=1e-10)
        np.testing.assert_array_equal(results[t.SLICE], sliced)
        self.assertFalse(results[t.NONE].any())

    def test_coordinate_and_behavior_gates(self):
        errors = {name: dict.fromkeys(t.ARMS, 1) for name in t.w.PANELS}
        for group in errors.values():
            group[t.MATCH] = 0.99
        self.assertTrue(r.transfer_passed(errors))
        errors[t.w.PANELS[1]][t.SLICE] = 0.99
        self.assertFalse(r.transfer_passed(errors))
        scores = {m: [set(range(5)) for _ in range(5)] for m in (t.BASE, *t.ARMS)}
        self.assertFalse(r.maintained(scores))
        scores[t.MATCH][3].add(7)
        self.assertTrue(r.maintained(scores))
        scores[t.SHIFT][2].add(7)
        self.assertFalse(r.maintained(scores))

    def test_error_identity_and_groups(self):
        groups = [[[i] for i in range(8)]]
        goal = np.ones((8, 2))
        zeros = np.zeros_like(goal)
        with patch.object(r.anatomy, "N", 100):
            metrics = r.anatomy.stats(goal, zeros, goal / 2, groups)
            np.testing.assert_allclose(metrics, [0.25, 1, 1, -0.75, -0.75, -0.75, 8])
            wrong = r.anatomy.stats(goal, zeros, -goal / 2, groups)
            self.assertEqual(wrong[3], 1.25)
            self.assertEqual(wrong[-1], 0)
            with self.assertRaises(ValueError):
                r.anatomy.stats(goal, zeros, goal, groups * 2)

    def test_export_and_generation_order(self):
        jobs = [*t.capture.jobs(), *t.jobs(), *trial.jobs()]
        marks = set()
        for job in jobs:
            self.assertNotIn(job.marker, marks)
            self.assertTrue(
                all(p in marks for p in job.requires if p.is_relative_to(t.ROOT))
            )
            marks.add(job.marker)
        self.assertTrue(set(r.milestones()) <= marks | {r.anatomy.job().marker})
        self.assertIsNot(t.w, trial.writer)
        self.assertEqual(jobs[-1].command[-1], t.RESET)

    def test_fresh_partial_report(self):
        qs = fresh.f.generate(63)[fresh.t.s.TEST]
        rows = [[q.uid, q.answer, 2, True, "closed"] for q in qs]
        rows[0][1] = ""
        teacher = NS(checked=lambda _: {"rows": rows})
        with (
            patch.object(
                fresh, "teacher_marker", return_value=NS(is_file=lambda: True)
            ),
            patch.object(fresh.f, "questions", return_value=qs),
            patch.object(fresh.f, "study", return_value=NS(teacher=lambda: teacher)),
        ):
            lines = fresh.reference()
        self.assertTrue(
            any("| All | 384 | 383 |" in x and " | 95 | 31 |" in x for x in lines)
        )
