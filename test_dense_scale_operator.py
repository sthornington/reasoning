"""Check isolated work transfers, token boundaries, constrained updates and outcome gates."""

from types import SimpleNamespace
from unittest import TestCase

import dense_scale_operator_report as report

fit = report.d
sw = report.work
w = sw.w


class WorkExchangeTests(TestCase):
    def test_work_split(self):
        end = w.reserve.END
        row = SimpleNamespace(tokens=8, state="early")
        self.assertEqual(w.prefix([45, 46, *end, 48, 2], row), [45, 46])
        path = [46] * w.reserve.CAP
        stop = SimpleNamespace(tokens=w.reserve.BUDGET - 22, state="limit")
        self.assertEqual(w.prefix(path + end + [49, 2], stop), path)
        self.assertRaises(ValueError, w.prefix, [45, 46, 35, 800, 122, 48, 2], row)
        self.assertRaises(ValueError, w.prefix, [45, 46, *end, 48, 2], stop)
        w.validate_work([45, 46], [None, "", 8, True, "early"])
        for bad in ([2], [35], [-1], [131072], [True], list(range(w.reserve.BUDGET))):
            self.assertRaises(
                ValueError, w.validate_work, bad, [None, "", 8, True, "early"]
            )

    def test_fixed_history(self):
        x = [1, 17, 11, 34, *w.reserve.END]
        y = [1, 17, 12, 34, *w.reserve.END]
        ids = [x, y]
        self.assertEqual(w.fixed(ids, [[], []]), ids)
        self.assertEqual(
            w.fixed(ids, [[78], [99, 21]]),
            [x[:-3] + [78] + x[-3:], y[:-3] + [99, 21] + y[-3:]],
        )
        self.assertRaises(ValueError, w.fixed, ids, [[]])
        self.assertRaises(ValueError, w.fixed, [x], [[35]])
        self.assertRaises(ValueError, w.fixed, [y[:-1]], [[]])

    def test_swap_direction(self):
        a, b = w.FILES
        low = {(a, a): 22, (a, b): 21, (b, a): 13, (b, b): 12}
        high = {k: 10 for k in low}
        self.assertEqual(sw.effects(low), (9, 9, 1, 1))
        self.assertTrue(sw.passed(low, high))
        self.assertFalse(sw.passed(low, low))
        self.assertFalse(sw.passed(low | {(b, b): 22}, high))
        self.assertFalse(sw.passed({(b, a): v for (a, b), v in low.items()}, high))
        self.assertRaises(
            ValueError, sw.agreement, [[1, "yes", 3, True]], [[2, "yes", 3, True]]
        )

    def test_recovery_gate(self):
        arms = {
            fit.LESS: [13, 5, 3, 3],
            fit.ZERO: [13, 5, 3, 4],
            fit.COPY: [12, 4, 3, 2],
            fit.NEXT: [13, 4, 3, 3],
            fit.MIRROR: [10, 2, 4, 1],
        }
        self.assertEqual(report.gate(arms), (True, False))
        self.assertEqual(report.gate(arms | {fit.LESS: [13, 5, 2, 4]}), (False, True))
        self.assertEqual(report.gate(arms | {fit.NEXT: [13, 5, 2, 4]}), (False, False))

    def test_pairs(self):
        a = [7, 8, 1, 2, 3, 4, 5, 34, 35, 6566, 1058]
        b = [7, 8, 11, 12, 3, 4, 5, 34, 35, 6566, 1058]
        self.assertEqual(fit.positions(a, b), [2, 3])
        self.assertRaises(ValueError, fit.positions, a, a)
        self.assertRaises(ValueError, fit.positions, a, b[:-1])
        self.assertRaises(ValueError, fit.positions, a, [1, 8, 11, *a[3:]])

    def test_dual_step_matches_primal(self):
        import numpy as np

        rng = np.random.default_rng(732)
        basis = np.linalg.qr(rng.normal(size=(18, 18)))[0]
        left = rng.normal(size=(18, 3))
        target = rng.normal(size=(11, 18))
        locked = basis[:, :5]
        update, stats = fit.update(left, np.concatenate([target, target[:2]]), locked)
        self.assertEqual(stats[0], 11)
        np.testing.assert_allclose(locked.T @ update, 0, atol=1e-11)
        free = basis[:, 5:]
        x = target / np.linalg.norm(target, axis=1)[:, None]
        g = x @ free
        expected = -free @ np.linalg.solve(
            g.T @ g + stats[1] * np.eye(13), g.T @ (x @ left)
        )
        np.testing.assert_allclose(update, expected, atol=1e-10)
        self.assertRaises(ValueError, fit.update, left, target, basis)
        self.assertRaises(ValueError, fit.unique_unit, target * 0)

    def test_metrics(self):
        import numpy as np

        rng = np.random.default_rng(12)
        left = rng.normal(size=(7, 2))
        right = rng.normal(size=(2, 5))
        x = rng.normal(size=(23, 7))
        values = fit.metrics(
            {k: x for k in fit.SITES},
            {fit.COPY: left, **{m: 0.25 * left for m in fit.EDITS}},
            right,
        )
        fit.validate(values)
        np.testing.assert_allclose(values[fit.LESS][fit.LESS], [0.0625, 0.5625])
        self.assertRaises(ValueError, fit.validate, values | {"extra": {}})

    def test_all_prerequisites_scheduled(self):
        jobs = [*report.capture.jobs(), *w.jobs(), *report.trial.jobs()]
        self.assertEqual(len(jobs), 36)
        have = set()
        for job in jobs:
            self.assertNotIn(job.marker, have)
            for p in job.requires:
                if p.is_relative_to(fit.ROOT) or p.is_relative_to(w.ROOT):
                    self.assertIn(p, have)
            have.add(job.marker)
        self.assertIn(w.marker(w.READ, w.c.RESET), have)
        self.assertEqual(len({x.key for x in jobs}), len(jobs))
