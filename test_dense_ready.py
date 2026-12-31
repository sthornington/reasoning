"""Check native gate logic, matched controls, file costs and trial isolation."""

import unittest

import dense_ready_report as report

fit, trial = report.fit, report.run


class Ready(unittest.TestCase):
    def test_all_control_paths_are_separate(self):
        jobs = list(trial.sequence()) + list(report.audit.jobs())
        self.assertEqual(len(jobs), 88)
        self.assertEqual(len({w.marker for w in jobs}), 88)
        self.assertEqual(len({w.key for w in jobs}), 88)
        self.assertFalse(
            {w.marker for w in jobs} & {w.marker for w in trial.old.sequence()}
        )
        for name in trial.PANELS:
            test = trial.panel(name)
            original = (
                trial.stations.stage()
                if name == "depth"
                else trial.PANELS[name].stage()
            )
            self.assertEqual(
                original.marker(trial.check.TEACHER), test.marker(trial.check.TEACHER)
            )
            for k in fit.FILES:
                joint = k + "-" + trial.check.JOINT
                self.assertEqual(original.marker(joint), test.marker(joint))
                reload = next(
                    w for w in jobs if w.marker == test.marker(k + "-" + fit.RESET)
                )
                self.assertTrue(
                    {test.marker(k + "-" + a) for a in fit.RULES}
                    <= set(reload.requires)
                )
                self.assertIn(test.marker(joint), reload.requires)
        with self.assertRaises(ValueError):
            fit.path(fit.FILES[0], "unknown")

    def numpy(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("Run numerical tests in the offline study image")
        return numpy

    def test_ready_turns_the_product_off(self):
        np = self.numpy()
        x = np.eye(16)
        factors = np.array([[v, q, v * q] for q in [-1, 1] for v in [-1, 1]])
        start = -np.ones(4) * 6
        scale = np.ones(16)
        gate, up = fit.design(x, factors, start, scale)
        units = fit.silu(x @ gate.T) * (x @ up.T)
        target = 3 * factors[:, -1] - start
        coef = fit.coefficients(units[:4], target)
        self.assertEqual(set(coef), set(fit.RULES))
        for method in (fit.PRODUCT, fit.DIRECT, fit.FREE):
            np.testing.assert_allclose(units[:4] @ coef[method], target, atol=0.01)
        np.testing.assert_allclose(
            units[:4] @ coef[fit.REVERSE] + start, -3 * factors[:, -1], atol=0.01
        )
        self.assertFalse(np.any(units @ coef[fit.OFF]))
        self.assertGreater(np.min(x[:4] @ gate[2]), 5)
        self.assertLess(np.max(x[4:] @ gate[2]), -9)
        for s in (-1, 1):
            signal = (fit.silu(np.array([6 + s])) - fit.silu(np.array([6 - s]))) / 2
            leak = (fit.silu(np.array([-10 + s])) - fit.silu(np.array([-10 - s]))) / 2
            self.assertTrue(abs(signal[0] - s) < 0.03 and abs(leak[0]) < 0.001)
        with self.assertRaises(ValueError):
            fit.design(x, -factors, start, scale)
        with self.assertRaises(ValueError):
            fit.coefficients(np.zeros_like(units[:4]), target)

    def test_weak_channels_and_blocks(self):
        np = self.numpy()
        x = np.arange(256 * 8)[None, :].astype(float)
        expected = list(range(0, 7 * 256, 256))
        self.assertEqual(fit.channels(x, np.ones_like(x)), expected)
        with self.assertRaises(ValueError):
            fit.channels(x[:, :512], np.ones_like(x[:, :512]))
        with self.assertRaises(ValueError):
            report.audit.leave_out(x, x)
        with self.assertRaises(ValueError):
            fit.quantize(np.zeros((6, fit.DIM)))
