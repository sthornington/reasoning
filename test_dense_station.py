import unittest

import dense_station_report as report

run, fit, forecast = report.run, report.fit, report.forecast


class InstalledWeights(unittest.TestCase):
    def test_switch_reference_and_reset(self):
        test = run.paired(True)
        for k in fit.FILES:
            baseline = k + "-" + run.check.JOINT
            self.assertEqual(
                test.marker(baseline), run.stations.stage().marker(baseline)
            )
            reset = k + "-" + fit.RESET
            work = next(
                w for w in run.paired_jobs(True) if w.marker == test.marker(reset)
            )
            self.assertIn(test.marker(baseline), work.requires)
            for a in fit.RULES:
                self.assertIn(test.marker(k + "-" + a), work.requires)
                self.assertNotEqual(
                    test.marker(k + "-" + a), run.paired(False).marker(k + "-" + a)
                )
        self.assertEqual(
            report.combined(True).marker("wide-joint"),
            run.stations.stage().marker("wide-joint"),
        )
        self.assertEqual(
            report.combined(False).marker("wide-joint"),
            run.reference.donor().marker("wide-joint"),
        )

    def test_battery_transfer_no_original_stations(self):
        task = report.battery.battery
        xs = list(task.cases())
        self.assertEqual(len({r["user"] for r in xs}), 384)
        self.assertTrue(
            {r["card"] for r in xs}.isdisjoint(q["card"] for q in task.source.cases())
        )
        rows = [
            [f"{q['gold']} {q['card']} {q['value'] / 10:.1f}", 10, True] for q in xs
        ]
        hit = task.assess(rows, 24)
        self.assertEqual(len(hit["conflict"]), 96)
        self.assertEqual(len(hit["groups"]), 12)
        self.assertEqual(len(hit["solved"]), 384)
        self.assertEqual(len(list(task.jobs())), 15)
        for i, q in enumerate(xs):
            self.assertEqual(q["value"], xs[i ^ 17]["value"])
            self.assertNotEqual(q["gold"], xs[i ^ 2]["gold"])
            self.assertEqual(q["gold"] == xs[i ^ 1]["gold"], q["left"] == q["right"])

    def test_matched_donor_partition(self):
        comparison = report.overlap({1, 2, 3, 4, 5}, {1, 2, 4, 6}, {1, 3, 6, 7})
        self.assertEqual(comparison, [5, 1, 2, 1, 1, 1, 2])

    def test_cue_changes_only_instruction_and_bare_is_invalid(self):
        cue = report.battery.cue
        before, after = list(cue.base.cases()), list(cue.cases())
        for a, b in zip(before, after, strict=True):
            self.assertEqual(a, {**b, "system": a["system"]})
            self.assertNotEqual(a["system"], b["system"])
        data = [[q["gold"], 2, True] for q in after]
        z = cue.assess(data, 24)
        self.assertEqual(
            report.battery.failures(data, z), [384, 0, 0, 0, 0, 0, 0, 384, 96]
        )
        self.assertEqual(len(list(cue.jobs())), 11)

    def test_paired_stations(self):
        self.assertEqual(
            report.by_station({384, 385, 416}, {385, 417, 418}), (1, 10, 1)
        )
        with self.assertRaises(ValueError):
            report.by_station({383}, set())

    def test_forecasts_and_schedule(self):
        y = [q[-1] for q in fit.probes.labels()[fit.TRAIN :]]
        self.assertEqual(forecast.stats(y), [192, 384, 96, 96])
        self.assertEqual(
            forecast.stats([y[j ^ 1] for j in range(len(y))]), [192, 192, 0, 96]
        )
        jobs = list(run.sequence()) + list(forecast.jobs())
        self.assertEqual(len(jobs), 54)
        self.assertEqual(len({w.marker for w in jobs}), 54)
        self.assertEqual(len({w.key for w in jobs}), 54)

    def test_three_comparisons_and_constant_shift(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Run numerical tests in the offline study image")
        y = np.array([q[-1] for q in fit.probes.labels()[: fit.TRAIN]])
        current = np.linspace(-2.0, 4.0, fit.TRAIN)
        donor = 1.5 * y
        updates = fit.targets(current, donor, y)
        np.testing.assert_allclose(updates[:, 0] + current, 3 * y)
        np.testing.assert_allclose(updates[:, 1] + current, donor)
        np.testing.assert_allclose(
            updates[:, 2] + current, 3 * y[np.arange(len(y)) ^ 1]
        )
        np.testing.assert_allclose(updates[:, 3], -current.mean())
        with self.assertRaises(ValueError):
            fit.targets(current, donor, y[:-1])
        rng = np.random.default_rng(772)
        x = rng.normal(size=(40, 80))
        guard = rng.normal(size=(10, 80))
        w = fit.solve(x, guard, updates[:40])
        self.assertLess(np.max(np.abs(guard @ w)), 1e-5)
        self.assertLess(np.mean((x @ w - updates[:40]) ** 2), 0.05)
