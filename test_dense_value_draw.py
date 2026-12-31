import unittest
from unittest.mock import patch

import dense_value_draw as draw
import dense_value_draw_report as report
import dense_value_files as files
import dense_value_tools as tools


class ValueComparison(unittest.TestCase):
    def test_physical_layout_checks(self):
        rows = {}
        for k, arm in files.FILES:
            base = 10_000_000 if k == files.WIDE else 8_000_000
            count = base + files.trial.fit.PARAMS * int(arm == files.COMBINED)
            rows[k + "-" + arm] = {
                "parameters": count,
                "bytes": count * 2,
                "model": (k + "-original" if arm == files.JOINT else k + "-edit"),
                "adapter": k + "-" + arm,
            }
        self.assertEqual(files.inspect_manifest(rows), rows)
        k = files.COMPACT[0]
        rows[k + "-" + files.COMBINED]["model"] = "new"
        with self.assertRaises(ValueError):
            files.inspect_manifest(rows)
        with self.assertRaises(ValueError):
            files.resolve(files.WIDE, files.COMBINED)

    def test_order_and_isolation(self):
        self.assertEqual(len(draw.excluded()), len(set(draw.excluded())))
        self.assertIsNot(draw.earlier, draw.suite())
        self.assertNotEqual(draw.earlier.SEAL, draw.suite().SEAL)
        self.assertNotEqual(draw.earlier.INPUTS, draw.suite().INPUTS)
        self.assertEqual(draw.suite().teacher.__defaults__, (draw.TEACHER,))
        self.assertEqual(draw.runner().f, draw.suite())
        self.assertEqual(len(set(draw.BUTTONS[0] + draw.BUTTONS[1])), 4)
        with (
            patch.object(files, "frozen", side_effect=ValueError("unfrozen")),
            patch.object(draw.secrets, "randbits") as gen,
        ):
            with self.assertRaisesRegex(ValueError, "unfrozen"):
                draw.register()
            gen.assert_not_called()

    def test_dependency_closure(self):
        jobs = list(draw.jobs())
        self.assertEqual(
            [j.marker for j in jobs[:4]],
            [files.FROZEN, draw.SEAL, draw.INPUTS, draw.TEACHER],
        )
        self.assertTrue(all(draw.TEACHER in j.requires for j in jobs[4:]))
        self.assertEqual(len({j.marker for j in [*jobs, *tools.jobs()]}), 15)
        for k, a in files.FILES:
            self.assertIn(files.prior(k, a), jobs[0].requires)
            self.assertIn(draw.marker(k, a), [j.marker for j in jobs])
        for i, key in enumerate(files.FILES):
            if i:
                self.assertIn(report.parent(key), files.FILES[:i])
            else:
                self.assertIsNone(report.parent(key))

    def test_teacher_retention_and_displacement(self):
        self.assertEqual(
            report.changes({1, 2}, {1, 3}, {2, 3, 4}), [2, 3, 2, 1, 2, 1, 1, 2, 1, 1]
        )
        self.assertEqual(tools.changes({2, 3, 4}, {1, 3}, {1, 2}), [3, 2, 1, 2, 1, 2])
        gold = {k: {1, 2, 3} for k in report.SKILLS}
        old = {k: {1} for k in report.SKILLS}
        new = {k: {1, 2} for k in report.SKILLS}
        self.assertTrue(report.passes(gold, old, new, True))
        self.assertFalse(report.passes(gold, old, new, False))
        self.assertFalse(report.passes(gold, old, {**new, "games": {2, 3}}, True))
        self.assertFalse(report.passes(gold, old, {**new, "draw 2": {1, 4}}, True))

    def test_order_sensitive_success(self):
        prior, rival = draw.earlier.p.ORDERS
        panels = {prior: ({"unaided": {"a", "b"}},), rival: ({"unaided": {"a", "c"}},)}
        with patch.object(
            report.prior.parallel, "compare", return_value=(2, 1, 2, 2, 2, 0)
        ):
            result, stable, gaps = report.result(
                panels, {rival: {"divergence": [1, 2]}}, [{"a"}, {"b", "c"}]
            )
        self.assertEqual(result["unaided"], {"a"})
        self.assertEqual(result["draw 2"], set())
        self.assertEqual(gaps, (2, 2, 2, 0))
        self.assertFalse(stable)

    def test_rank_budget_and_station_rule(self):
        import dense_value_ranks as r

        table = [[1, 0.8, 0.7], [1, 0.4, 0.2], [1, 0.3, 0.05]]
        self.assertEqual(r.allocate(table, 12, (0, 4, 8)), [0, 4, 8])
        self.assertEqual(r.allocate([[1, 1]] * 3, 4, (0, 4)), [0, 0, 4])
        with self.assertRaises(ValueError):
            r.allocate([[1]], 4, (0,))
        with self.assertRaises(ValueError):
            r.rotate([4] * 24)
        scores = {
            k: {"mean": [v], "stations": [v] * 4}
            for k, v in zip(r.MODES, [0.39, 0.43, 0.42, 0.36, 0.32], strict=True)
        }
        self.assertEqual(r.decision(scores), (True, True, 4))
        scores[r.SELECTED]["stations"] = [0.5, 0.5, 0.4, 0.4]
        self.assertEqual(r.decision(scores), (False, True, 2))

    def test_residual_projection_and_accounting(self):
        import numpy as np

        import dense_value_ranks as r

        g = np.random.default_rng(227)
        x = g.normal(size=(8, 7, 6))
        y = x @ g.normal(size=(6, 4))
        pred = r.predictions(x[:4], y[:4], x[4:], (0, 2, 4))
        self.assertTrue(np.allclose(pred[4], pred[r.FREE]))
        self.assertFalse(pred[0].any())
        q = r.loss(y[4:], pred[4])
        self.assertAlmostEqual(q[0], sum(q[1:4]))
        self.assertLess(q[0], q[4] + 0.01)
        self.assertAlmostEqual(r.loss(y[4:], pred[0])[0], 1)

    def test_swapping_interventions_keeps_mean(self):
        import numpy as np

        import dense_value_sixteen as s

        rng = np.random.default_rng(275)
        y = rng.normal(size=(8, 7, 10))
        y[:, 6] = 0
        full = y.copy()
        a = s.targets(y)
        self.assertTrue(np.array_equal(full, a[s.FULL]))
        self.assertTrue(np.array_equal(full[:, 3:], a[s.SWAP][:, 3:]))
        self.assertTrue(np.array_equal(-full[:, :3], a[s.SWAP][:, :3]))
        self.assertTrue(np.allclose((a[s.SWAP] + y) / 2, a[s.CENTER]))
        y[1, 6, 0] = 1
        with self.assertRaises(ValueError):
            s.targets(y)

    def test_independent_higher_rank_and_restore(self):
        import dense_value_sixteen as s

        k = next(iter(s.lesson.layout.FILES))
        self.assertEqual(s.writer().PARAMS, 4 * s.prior.PARAMS)
        self.assertNotEqual(s.writer().done(k), s.prior.done(k))
        for arm in s.ORDER:
            self.assertNotIn(
                s.marker(k, arm), {s.trial.marker(k, m) for m in s.trial.ORDER}
            )
            self.assertEqual(s.experiment().stage(k).marker(arm), s.marker(k, arm))
        self.assertEqual(s.marker(k, s.SMALL), s.trial.marker(k, s.prior.FULL))
        self.assertEqual(
            s.marker(k, s.trial.initial(k)), s.trial.marker(k, s.trial.initial(k))
        )

    def test_sixteen_decision_needs_both_control_and_retention(self):
        import dense_value_sixteen as s

        old = {"agreement": {4, 5}, "conflict": set()}
        small = {"agreement": {6}, "conflict": set()}
        ids = {j * 32 for j in range(12, 24)}
        new = {"agreement": {4, 5, 6}, "conflict": ids}
        results = {s.ZERO: old, s.CENTER: old, s.SWAP: old, s.FULL: new}
        self.assertTrue(s.passes(old, small, results))
        for key in (s.CENTER, s.SWAP):
            self.assertFalse(s.passes(old, small, {**results, key: new}))
        new["agreement"].discard(6)
        self.assertFalse(s.passes(old, small, results))
        new["agreement"] = {5, 6}
        self.assertFalse(s.passes(old, small, results))
