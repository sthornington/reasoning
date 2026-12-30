import itertools
import unittest

import dense_position_fit as fit

n = fit.n
c = fit.cap


class PositionIntervention(unittest.TestCase):
    def test_sample_is_chronological_and_disjoint_from_final(self):
        sizes = [7, 50, 181, 511, 512]
        x = c.positions(sizes)
        self.assertEqual(x, c.positions(sizes))
        for n, items in zip(sizes, x, strict=True):
            self.assertEqual(items, sorted(set(items)))
            self.assertEqual(len(items), 5)
            self.assertEqual(items[0], 0)
            self.assertEqual(items[-1], n - 2)
        with self.assertRaises(ValueError):
            c.positions([6])

    def test_controls_and_exact_rollbacks(self):
        jobs = list(n.jobs())
        self.assertEqual(len(jobs), 18)
        self.assertEqual(len({j.marker for j in jobs}), 18)
        for a, b in itertools.pairwise(jobs):
            self.assertIn(a.marker, b.requires)
        for k in n.e.LAYOUTS:
            self.assertEqual(n.paths(k, n.OFF)[1], n.e.path(k, 4))
            for arm in n.PATCH:
                self.assertEqual(n.paths(k, arm), n.paths(k, n.ON))
        self.assertEqual(fit.job().requires, (c.SEEN,))

    def test_output_refit_and_zero_control(self):
        import numpy as np

        x = np.eye(4)
        y = np.arange(12).reshape(4, 3)
        fitted = fit.regress(x, y, x, 3 * y)
        np.testing.assert_allclose(fitted[fit.ALL], 2 * y)
        np.testing.assert_allclose(fitted[fit.ZERO], y * 0.5)
        with self.assertRaises(ValueError):
            fit.regress(x, y, x[:3], y)

    def test_held_positions_never_enter_fitting(self):
        import numpy as np

        g = np.random.default_rng(2193)
        z = g.normal(size=(6, 768, 7))
        y = g.normal(size=(6, 768, 11))
        x = g.normal(size=y.shape)
        before = fit.scale(z, y, x)
        for a in (z, y, x):
            a[:, 512:] = np.nan
        after = fit.scale(z, y, x)
        for left, right in zip(before, after, strict=True):
            np.testing.assert_array_equal(left, right)
        y[:, 512:] = 1
        a, b, c, d = fit.scale(y, y, y)
        for sample in (a, b, c, d):
            self.assertAlmostEqual(np.linalg.norm(sample), 1)


class PositionMetrics(unittest.TestCase):
    def test_earlier_positions_must_win_on_each_panel(self):
        import dense_position_metrics as m

        data = {
            k: {
                arm: {group: [value] for group in m.SETS}
                for arm, value in ((n.BEFORE, 0.75), (n.LAST, 0.1))
            }
            for k in n.e.LAYOUTS
        }
        self.assertTrue(m.meets_position(data))
        last = data[n.e.LAYOUTS[-1]]
        last[n.LAST][m.SETS[-1]][0] = 0.75
        self.assertFalse(m.meets_position(data))
        last[n.LAST][m.SETS[-1]][0] = 0.1
        last[n.BEFORE][m.SETS[0]][0] = 0.749
        self.assertFalse(m.meets_position(data))

    def test_level_and_change_are_distinct(self):
        import numpy as np

        import dense_position_metrics as m

        rng = np.random.default_rng(103)
        ref = rng.normal(size=(480, 6))
        donor = ref * 2
        base = m.score((ref, ref), ref, donor, (ref, ref))
        for values in base.values():
            self.assertEqual(values, [0, 0, 0, 0])
        switched = ref.copy()
        switched[256:] = ref[256:].reshape(112, 2, -1)[:, ::-1].reshape(224, -1)
        data = m.score((ref, ref), ref, donor, (donor, switched))
        self.assertEqual(data["check"], [1, 1, 0, 0])
        self.assertEqual(data["reasoning"][3], 4)
        with self.assertRaises(ValueError):
            m.score((ref, ref), ref, ref, (ref, ref))
        with self.assertRaises(ValueError):
            m.reasoning(ref[:223], ref[:223])

    def test_repair_must_improve_every_comparison(self):
        import dense_position_metrics as m

        data = {
            k: {
                arm: {s: [0, 0, v, v] for s in m.SETS}
                for arm, v in ((fit.ALL, 0.5), (fit.ZERO, 1), (n.RESET, 1))
            }
            for k in n.e.LAYOUTS
        }
        self.assertTrue(m.improves(data))
        data[n.e.LAYOUTS[0]][fit.ZERO]["reasoning"][3] = 0.5
        self.assertFalse(m.improves(data))

    def test_every_control_reloaded_per_mode(self):
        import dense_position_metrics as m

        for mode in m.t.MODES:
            jobs = list(m.t.jobs(mode))
            self.assertEqual(len({j.marker for j in jobs}), 10)
            for a, b in itertools.pairwise(jobs):
                self.assertIn(a.marker, b.requires)
        self.assertIn(m.file(m.PROBE), m.job(m.REFIT).requires)
        self.assertIn(list(m.t.jobs(n.v.TRACE))[-1].marker, m.job(m.REFIT).requires)
