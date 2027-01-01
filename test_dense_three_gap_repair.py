"""Check the paired substitute and its deliberate negative control."""

from itertools import pairwise
from unittest import TestCase

import dense_three_boundary_cases as base
import dense_three_gap_repair as z
import dense_three_stock_report as stock

fit, paired = z.fit, z.fit.paired


class RepairTest(TestCase):
    def test_reversals(self):
        qs = stock.stock.questions()
        self.assertIsInstance(qs[0], base.Case)
        good = stock.direction(qs, [q.answer for q in qs])
        self.assertEqual(good, [192, 0, 0, 96, 96, 0] + [192] * 7)
        self.assertEqual(
            stock.direction(qs, ["YES"] * len(qs)), [192, 192, 0, 0, 0, 0] + [0] * 7
        )
        self.assertRaises(ValueError, stock.direction, qs, [""] * 3)
        self.assertEqual(
            stock.direction(qs, [""] * len(qs)), [192, 0, 0, 0, 0, 192] + [0] * 7
        )

    def test_no_identity_or_leakage_between_groups(self):
        splits = (9, 11, 3)
        ids = fit.permutation(splits)
        start = 0
        for n in splits:
            expected = list(range(start, start + n))
            self.assertEqual(sorted(ids[start : start + n]), expected)
            self.assertTrue(all(ids[i] != i for i in expected))
            start += n
        self.assertRaises(ValueError, fit.permutation, (1, 3))

    def test_paired_solve_and_real_scaling(self):
        import numpy as np

        rng = np.random.default_rng(234)
        x = rng.normal(size=(22, 33))
        y = rng.normal(size=(22, 17))
        read = rng.normal(size=(17, 5))
        splits = (6, 8, 8)
        full, aligned, sham = fit.solve(x, y, read, splits)
        expected = x.T @ np.linalg.solve(
            x @ x.T + np.eye(len(x)) * fit.RIDGE * (x * x).sum() / len(x), y
        )
        for w, v in (full, aligned):
            np.testing.assert_allclose(w, expected @ v, atol=1e-9)
        order = fit.permutation(splits)
        self.assertGreater(np.linalg.norm(aligned[0] - sham[0]), 0.1)
        np.testing.assert_allclose(sham[1], aligned[1])
        np.testing.assert_allclose(
            sham[0],
            x.T
            @ np.linalg.solve(
                x @ x.T + np.eye(len(x)) * fit.RIDGE * (x * x).sum() / len(x),
                y[order] @ aligned[1],
            ),
            atol=1e-9,
        )
        w, v = aligned
        np.testing.assert_allclose(v @ v.T @ read, read, atol=1e-9)
        a, b = np.zeros((16, 33), "<f2"), np.zeros((17, 16), "<f2")
        a[0] = 1
        b[:, 0] = 2
        new_a, new_b = fit.fill(a, b, w, v)
        np.testing.assert_allclose(
            ((x @ new_a.T) @ new_b.T - (x @ a.T) @ b.T) / 8, x @ w @ v.T, atol=0.004
        )
        self.assertRaises(ValueError, fit.fill, new_a, new_b, w, v)

    def test_template_and_jobs(self):
        self.assertLessEqual(paired.N + len(paired.REPEATS), 2400)
        self.assertIn('"l_out-14"', paired.program(fit.SHORT))
        self.assertIn('"l_out-18"', paired.program(fit.BASE))
        for p in (*z.PANELS, z.TOOLS):
            jobs = list(z.jobs(p))
            self.assertIn(fit.READY, jobs[0].requires)
            self.assertEqual(jobs[-1].marker, z.marker(p, fit.RESET))
            for a, b in pairwise(jobs):
                self.assertIn(a.marker, b.requires)
            for a in fit.EDITS:
                self.assertEqual(z.replacement().head(a), z.cut.head(fit.SHORT))
                self.assertEqual(z.evidence().binary(a), z.old.binary(fit.SHORT))
