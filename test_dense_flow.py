"""Controls for paired activation capture, input exchange and compressed edits."""

import unittest

import dense_flow_fit as fit
import dense_path_exchange as exchange
import dense_path_metrics as metrics

f, d, cpu = fit.f, fit.d, metrics.cpu


class Measurements(unittest.TestCase):
    def test_exact_repeats(self):
        length = (len(cpu.POSITIONS) + len(cpu.CHECK)) * cpu.trace.STRIDE
        data = bytearray(length)
        cpu.verify(data)
        data[-1] = 1
        self.assertRaises(ValueError, cpu.verify, data)
        self.assertRaises(ValueError, cpu.verify, b"")
        self.assertEqual(len(set(cpu.POSITIONS)), 24)
        self.assertTrue(all(512 <= i < 768 for i in cpu.POSITIONS))
        self.assertEqual(cpu.key(cpu.RESET), d.ORIGINAL)

    def test_residual_accounting(self):
        import numpy as np

        zero = np.zeros((2, 3))
        one = zero + 1
        self.assertEqual(metrics.compare(zero, one, one, one), [1, 1, -2, 0, 1])
        self.assertEqual(metrics.compare(zero, one, one, 3 * one), [1, 1, 2, 4, 1])
        self.assertRaises(ValueError, metrics.compare, one, one, one, one)
        self.assertRaises(ValueError, metrics.compare, zero, one, one, one[:1])
        self.assertEqual(metrics.geometry(one, -2 * one), [9, -1, 2])
        self.assertRaises(ValueError, metrics.geometry, one, zero)
        self.assertEqual(exchange.split(one, 2 * one, one, one), [1, 1, -2, 0, 0])
        self.assertEqual(exchange.split(one, one, one, 2 * one), [0, 0, 0, 0, 0.25])

    def test_controls_keep_pairs(self):
        import numpy as np

        x = np.arange(256 * 2).reshape(256, 2)
        groups = metrics.groups(x, True)
        self.assertEqual([len(g) for g in groups], [64] * 4 + [32] * 4)
        idx = np.asarray(cpu.POSITIONS) - 512
        work, tools, changes, contrast = metrics.groups(x[idx], False)
        np.testing.assert_array_equal(work, x[idx[:16]])
        np.testing.assert_array_equal(tools, x[192:200])
        np.testing.assert_array_equal(changes, np.full((8, 2), -2))
        np.testing.assert_array_equal(contrast, groups[-1][:4])
        self.assertRaises(ValueError, metrics.groups, x[:16], False)
        top = np.asarray(
            [[1, 1, 128, 1], [1, 1, 70000, 1], [3, 1, 5, 2], [0, 1, 13, 4]]
        )
        self.assertEqual(metrics.top(top).tolist(), [128, 14089, 57445, 13])
        self.assertRaises(ValueError, metrics.top, np.asarray([[0, 1, 14089, 4]]))

    def test_equal_weight_comparison(self):
        import numpy as np

        parent = np.asarray([[1.0], [2.0], [4.0]])
        guided = metrics.paired_errors(parent, parent + 1)
        rival = metrics.paired_errors(parent, parent + [[2.0], [1.0], [0.0]])
        data = {d.ARMS[0]: {"changes": guided}, d.PACKED: {"changes": rival}}
        self.assertIn("1 | 1 | 1 | 0.250000", metrics.pair_table(data)[-1])
        rival[0][1] = 2
        self.assertRaises(ValueError, metrics.pair_table, data)
        self.assertRaises(ValueError, metrics.paired_errors, parent * 0, parent)


class Pairing(unittest.TestCase):
    def test_shared_directions_and_sign(self):
        import numpy as np

        x = np.random.default_rng(1143).normal(size=(512, 24)).astype("f")
        for scale in (1, 2, 0.5):
            student, delta, r = fit.bases(x * scale, x)
            self.assertEqual(student.shape, (24, 16))
            np.testing.assert_allclose(delta, (1 - scale) * student, atol=1e-8)
            self.assertGreater(r, 0)
            self.assertLess(r, 1)
            weighted = fit.e.calibration(x)
            vals = np.linalg.eigvalsh(weighted.T @ weighted)
            self.assertAlmostEqual(r, sum(vals[-16:]) / sum(vals))
            np.testing.assert_allclose(
                np.sum(student**2, axis=0), vals[-16:] / len(weighted), rtol=1e-5
            )
        self.assertRaises(ValueError, fit.bases, x[:256], x[:256])
        self.assertRaises(ValueError, fit.bases, x, x[:256])
        self.assertRaises(ValueError, fit.bases, x, x * 0)

    def test_reject_different_magnitude_duplicate_or_no_gain(self):
        good = {
            "counts": [3, 4],
            "energy": [[3, 5, 0], [1, 2, 7], [4, 5, 7]],
            "files": ["a", "b"],
            "fraction": 0.85,
        }
        fit.validate(fit.PAIRED, good)
        for change in [
            {"files": ["a", "a"]},
            {"counts": [1, 25]},
            {"energy": [[3, 5, 0], [3, 2, 7], [4, 5, 7]]},
            {"energy": [[3, 5, 0], [2, 2, 7], [4, 5, 6]]},
        ]:
            self.assertRaises(ValueError, fit.validate, fit.PAIRED, good | change)

    def test_checkpoints_and_replays(self):
        jobs = [
            *f.initial(),
            *f.follow(),
            *metrics.jobs(),
            *f.trials(("tools", "reserve", "year", "direct", "resident")),
        ]
        self.assertEqual(len(jobs), 44)
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        self.assertIn(f.marker(d.PACKED), jobs[1].requires)
        for k in d.FLOW_ORDER:
            self.assertIn(f.FIT, f.capture_job(k).requires)
        for job in [*metrics.jobs(), *f.trials(("tools", "reserve"))]:
            self.assertIn(f.marker(f.PARENT_REPEAT), job.requires)
        self.assertEqual(f.key(f.PARENT_REPEAT), d.ORIGINAL)
        self.assertEqual(f.t.model(d.FLOW_RESET), d.model(d.PACKED))
        self.assertRaises(ValueError, f.marker, "unregistered")
        self.assertEqual(len(fit.KEYS), 52)
        self.assertNotIn(fit.e.TABLE, fit.KEYS)
        self.assertIn("source[j]*drift[j][r]", fit.source())
