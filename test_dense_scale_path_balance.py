"""Protect paired subspace controls, independent test panels and reload paths."""

from unittest import TestCase
from unittest.mock import patch

import dense_scale_path_balance_trial as trial

a, b = trial.balance, trial.old


class TestBalance(TestCase):
    def test_readers(self):
        import numpy as np

        rng = np.random.default_rng(7824)
        reader = rng.normal(size=120) / 10
        write = rng.normal(size=9)
        inputs = rng.normal(size=(48, 120))
        guard = rng.normal(size=(5, 120))
        start = rng.normal(size=(48, 9))
        end = rng.normal(size=(48, 9))
        depth = np.repeat([1, 2, 4, 8], 12)
        basis, projs = a.solve(inputs, start, end, depth, guard, reader, write, (9, 9))
        self.assertTrue(np.array_equal(basis[0], write))
        self.assertFalse(np.any(projs[a.NULL]))
        self.assertTrue(np.allclose(projs[a.PAIR] + projs[a.NEG], 2 * projs[a.MEAN]))
        for m in (a.MEAN, a.PAIR, a.NEG):
            self.assertTrue(np.array_equal(projs[m][:, 0], reader))
            self.assertTrue(np.allclose(guard @ projs[m][:, 1:], 0))
        common = inputs @ projs[a.PAIR][:, 1:10]
        specific = inputs @ projs[a.PAIR][:, 10:]
        self.assertTrue(np.allclose(common[::2], common[1::2]))
        self.assertTrue(np.allclose(specific[::2], -specific[1::2]))
        new = (inputs @ projs[a.PAIR]) @ basis
        mean_only = (inputs @ projs[a.MEAN]) @ basis
        self.assertLess(
            np.linalg.norm(end - start - new), np.linalg.norm(end - start - mean_only)
        )
        # The ridge penalty deliberately biases the fit. With it removed and
        # full output rank, this underdetermined example should interpolate.
        with patch.object(a.b, "RIDGE", 0.0):
            exact, p = a.solve(inputs, start, end, depth, guard, reader, write, (9, 9))
        np.testing.assert_allclose(
            (inputs @ p[a.PAIR]) @ exact, end - start, atol=1e-10
        )
        self.assertRaises(ValueError, a.relative, inputs, np.zeros_like(start), 4)
        depth[0] = 8
        self.assertRaises(
            ValueError, a.solve, inputs, start, end, depth, guard, reader, write
        )

    def test_outliers(self):
        import numpy as np

        y = np.zeros((144, 3))
        y[::2] = 1
        y[:24:2] = 100
        delta = y.copy()
        delta[24:] = 0
        err, wins, med, share, trim = a.spread(y, delta)
        self.assertLess(err, 0.001)
        self.assertGreater(share, 0.999)
        self.assertEqual((wins, med, trim), (2, 1, 1))
        self.assertRaises(ValueError, a.spread, delta, y)

    def test_uses_its_own_bank(self):
        with patch.object(a, "_verify_files") as check:
            a.d.checked(verify=True)
            check.assert_called_once_with(a.d.READY, verify=True)
        with patch.object(b, "_verify_choices") as check:
            b.probe.checked()
            check.assert_called_once_with(b.probe.READY)
        self.assertNotEqual(b.d.READY, a.d.READY)
        for mode in (b.TAG, b.TOOLS, b.t.LONG):
            items = list(trial.jobs(mode))
            prior = list(b.jobs(mode))[-1].marker
            self.assertEqual(len(items), 5)
            for item in items:
                self.assertTrue(item.marker.is_relative_to(a.d.ROOT))
                self.assertIn(a.AUDIT, item.requires)
                self.assertIn(prior, item.requires)
                self.assertIn(a.d.READY, item.requires)
                self.assertIn(trial.SCRIPT.name, item.command)

    def test_tool_prerequisites_are_scheduled(self):
        import dense_scale_path_controls as controls

        for name, driver in controls.DRIVERS.items():
            items = list(controls.jobs(name))
            markers = {v.marker for v in items}
            self.assertEqual(len(items), len(markers))
            self.assertEqual(len(items), 2 * (1 + len(driver.d.ARMS)))
            first = next(driver.jobs(driver.TOOLS))
            for panel in controls.PANELS:
                path = driver.experiment().panel(panel).marker(driver.c.RESET)
                self.assertIn(path, first.requires)
                self.assertIn(path, markers)
            for job in items:
                self.assertEqual(job.command[-4:-2], (controls.SCRIPT.name, name))
                self.assertIn(driver.d.READY, job.requires)
