"""Independent controls for score sensitivity, fixed-length edits and outcome gates."""

from unittest import TestCase

import dense_scale_response_report as report
import dense_scale_response_solve as s


class ResponseTests(TestCase):
    def test_coordinates(self):
        import numpy as np

        rng = np.random.default_rng(218)
        left = rng.normal(size=(22, 12))
        rows = np.linalg.qr(rng.normal(size=(31, 12)))[0].T
        rows[3] *= 0.991
        a, b, h = s.probe.coordinates(left, rows)
        np.testing.assert_allclose(a @ b, left @ rows, atol=1e-11)
        np.testing.assert_allclose(b @ b.T, np.eye(12), atol=1e-11)
        np.testing.assert_allclose(h @ b, rows, atol=1e-11)
        q = np.linalg.qr(rng.normal(size=(12, 12)))[0]
        x = rng.normal(size=(50, 22))
        changed = a @ q @ np.linalg.inv(h) @ rows
        np.testing.assert_allclose(
            np.linalg.norm(x @ changed, axis=1),
            np.linalg.norm(x @ left @ rows, axis=1),
            atol=1e-10,
        )
        self.assertRaises(ValueError, s.probe.coordinates, left, rows * 0.7)

    def test_orthogonal_linear_loss(self):
        import numpy as np

        rng = np.random.default_rng(3900)
        z = rng.normal(size=(63, 12))
        g = rng.normal(size=z.shape)
        scores = rng.normal(size=len(z))
        y = rng.choice([-1, 1], len(z))
        alpha = s.weights(scores, y)
        q, (total, _) = s.optimal(z, g, alpha)
        inverse, _ = s.optimal(z, g, -alpha)
        np.testing.assert_allclose(q, -inverse, atol=1.0e-10)

        def decrease(r):
            step = (z @ r * g).sum(axis=1)

            def loss(t):
                return np.logaddexp(0, -y * (scores + t * step)).sum()

            return (loss(-1.0e-6) - loss(1.0e-6)) / (2.0e-6)

        self.assertAlmostEqual(decrease(q), total, places=6)
        for _ in range(20):
            other = np.linalg.qr(rng.normal(size=q.shape))[0]
            self.assertLess(decrease(other), total)
        self.assertRaises(ValueError, s.optimal, z, g, alpha * 0)
        self.assertRaises(ValueError, s.weights, scores, np.zeros_like(y))

    def test_mixture_predictability(self):
        import numpy as np

        rng = np.random.default_rng(233)
        grad = rng.normal(size=(60, 12))
        z = rng.normal(size=grad.shape)
        base = rng.normal(size=len(z))
        mixtures = s.probe.mixtures(z)
        a = np.column_stack(
            [base + sign * (grad * v).sum(axis=1) for v in mixtures for sign in (1, -1)]
        )
        out = s.linear_tests(grad, base, a, z)
        self.assertTrue(report.linear_pass(out))
        for tests in out.values():
            for error, sim, count, n in tests:
                self.assertAlmostEqual(error, 0)
                self.assertAlmostEqual(sim, 1)
                self.assertEqual(count, n)
        a[:, -1] = a[:, -2]
        self.assertRaises(ValueError, s.linear_tests, grad, base, a, z)
        a[:, -1] = base + 0.5 * (a[:, -2] - base)
        self.assertFalse(report.linear_pass(s.linear_tests(grad, base, a, z)))

    def test_no_averaging_losses(self):
        ref = report.d.REF
        x = {m: (4, 1, 0) for m in report.d.ARMS}
        x[s.AIM] = (5, 2, 1)
        controls = [True] * 5
        a = {m: (11, 13) for m in x}
        self.assertTrue(report.passes([x, x], a, controls))
        for m in (ref, s.LOCAL, s.MIX, s.OPP):
            self.assertFalse(report.passes([x, {**x, m: (0, 2, 0)}], a, controls))
        self.assertFalse(report.passes([x, x], {**a, s.AIM: (10, 18)}, controls))
        self.assertFalse(report.passes([x, x], {**a, ref: (11, 14)}, controls))
        self.assertFalse(report.passes([x, x], a, [False] + controls[1:]))
        self.assertRaises(ValueError, report.passes, [x], a, controls)

    def test_matched_thresholds(self):
        import dense_scale_response_year_report as yr

        sets = {l: {"minimal": {1, 2, 3}, "reading": {5}} for l in yr.y.s.LABELS}
        changed = {
            "first": {"minimal": {1, 3, 7}, "reading": {5}},
            "second": {"minimal": {1, 2}, "reading": set()},
        }
        x = yr.outcomes({yr.y.OLD: sets, yr.y.NEW: changed})
        self.assertEqual(x["search", "both", "both"], {1})
        self.assertEqual(x["reading", "both", "both"], set())
        self.assertEqual(len(x["search", "pooled", "both"]), 4)
        good = dict.fromkeys(x, 3)
        less = dict.fromkeys(x, 2)
        scores = {m: less for m in yr.y.ORDER}
        self.assertTrue(yr.passed({**scores, yr.d.REF: good}))
        self.assertFalse(yr.passed({**scores, yr.d.REF: good, yr.d.COPY: good}))
        self.assertFalse(
            yr.passed({**scores, yr.d.REF: {**good, ("reading", "pooled", "both"): 1}})
        )

    def test_resample_subject_not_question(self):
        from dense_scale_context_subjects import by_subject

        target = {
            (str(g), (i + g * 12, c, True))
            for g in (0, 1)
            for i in range(12)
            for c in range(4)
        }
        added = {key for key in target if key[1][0] == 3}
        result = by_subject(target, set(), added)
        self.assertEqual(result[:7], [4, 0, 24, 1, 23, 0, 4])
        self.assertRaises(ValueError, by_subject, target - added, set(), added)

    def test_isolated_positions(self):
        from dense_scale_response_positions_report import changes

        zero = [0.0, 0.0, 0.0, 0.0]
        early = [1.0, 0.0, 2.0, 1.0]
        last = [0.0, 2.0, 1.0, 1.0]
        full = [1.0, 2.0, 3.0, 2.0]
        winners = [[1, 1, 1, 1], [2, 2, 1, 1], [2, 1, 2, 1], [2, 2, 2, 2]]
        (a, b, residual), counts = changes([zero, early, last, full], winners)
        self.assertEqual(counts, [1, 1, 1, 1])
        self.assertEqual(residual, 0)
        self.assertAlmostEqual(a, 6 / 18)
        self.assertAlmostEqual(b, 6 / 18)
        self.assertRaises(ValueError, changes, [zero] * 4, winners)
        (a, b, residual), _ = changes([zero, zero, full, full], winners)
        self.assertEqual((a, b, residual), (1, 0, 0))

    def test_exact_repeats(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import dense_scale_response_positions as p

        with (
            TemporaryDirectory() as folder,
            patch.object(p, "N", 2),
            patch.object(p, "DUP", (1,)),
        ):
            path = Path(folder) / "exchange.bin"
            path.write_bytes(b"x" * p.STRIDE + b"y" * p.STRIDE * 2)
            self.assertEqual(len(list(p.slices(path))), 3)
            path.write_bytes(b"x" * p.STRIDE + b"y" * p.STRIDE + b"z" * p.STRIDE)
            self.assertRaises(ValueError, list, p.slices(path))
            path.write_bytes(b"")
            self.assertRaises(ValueError, list, p.slices(path))
