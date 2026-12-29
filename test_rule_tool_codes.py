"""Control reversible edits, paired forecasts, and independent evaluation order."""

import unittest

import numpy as np
import torch

import campaign
import rule_opening as op
import rule_opening_report as report
import rule_tool_codes as c


class Codes(unittest.TestCase):
    def test_q3_layout_and_shared_bytes(self):
        import bit_tensors

        gg = bit_tensors.library()
        data = np.random.default_rng(51).integers(
            0, 256, size=(13, 110), dtype=np.uint8
        )
        data[:, 108:] = np.array([0, 48], dtype=np.uint8)
        idx = list(range(256))
        values, steps = c.layout(data, idx)
        full = gg.dequantize(data, gg.GGMLQuantizationType.Q3_K)
        np.testing.assert_array_equal(values * steps, full)
        # Some selected columns share low bits, high bits, or both with others.
        subset = [0, 31, 32, 64, 67, 95, 96, 128, 160, 192, 224, 255]
        desired = -values[:, subset] - 1
        edited = c.replace(data, subset, desired)
        expected = full.copy()
        expected[:, subset] = desired * steps[:, subset]
        np.testing.assert_array_equal(
            gg.dequantize(edited, gg.GGMLQuantizationType.Q3_K), expected
        )
        np.testing.assert_array_equal(
            c.replace(edited, subset, values[:, subset]), data
        )
        np.testing.assert_array_equal(data[:, 96:], edited[:, 96:])
        self.assertRaises(ValueError, c.layout, data, [3, 3])
        self.assertRaises(ValueError, c.replace, data, subset, desired + 9)

    def test_step_constraints(self):
        u = np.eye(16)
        values = np.ones((16, 4), dtype=np.int16)
        values[0, :] = [-4, -3, 2, 3]
        step = np.ones_like(values, dtype=float)
        step[3, 1] = 0
        delta = c.solve(u, values, step)
        self.assertEqual(delta[0].tolist(), [0, 1, -1, 0])
        self.assertFalse(delta[4:].any())
        self.assertEqual(delta[3, 1], 0)
        before = u @ (values * step)
        a, b = [c.response(u, (values + i * delta) * step, before) for i in (1, -1)]
        self.assertLess(a[0], np.sqrt(np.mean(before[:4] ** 2)))
        self.assertGreater(b[0], np.sqrt(np.mean(before[:4] ** 2)))
        self.assertEqual(a[2:], [0, 0])
        self.assertRaises(ValueError, c.solve, u[:7], values, step)

    def test_product_replay(self):
        residual = torch.tensor([[1.0, 3.0, 0.0, 0.0]], dtype=torch.double)
        z = dict.fromkeys(op.ORDER, torch.ones((1, 1), dtype=torch.double))
        z["repacked"] = torch.zeros_like(z[op.mix.BOTH])
        down = dict.fromkeys(
            op.ORDER, torch.tensor([[0.0], [3.0], [0.0], [0.0]], dtype=torch.double)
        )
        result = op.replay(residual, z, down, torch.eye(4, dtype=torch.double))
        self.assertEqual(result["repacked"], {"choice": [0], "gap": [0.0]})
        self.assertEqual(result[op.mix.BOTH], {"choice": [1], "gap": [3.0]})

    def test_paired_openings(self):
        self.assertEqual(
            report.compare([1, 1, 1, 1], [1, 2, 2, 0], [1, 1, -1, 0], [1, 2, 2, -1]),
            [3, 3, 1, 1, 2],
        )
        first = [["facts", "x", 4], ["web", "a", 5]]
        second = [["facts", "x", 5], ["web", "b", 5]]
        self.assertEqual(report.first_change(first, second), (2, "web", "web"))
        self.assertRaises(ValueError, report.first_change, first, first)

    def test_queue_and_controls(self):
        jobs = list(campaign.plan())
        t = op.trial
        for job in [op.job(), c.job()]:
            self.assertEqual(jobs.count(job), 1)
        for k in t.STUDIES:
            self.assertIn(op.DONE, t.job(k, "tools").requires)
            for kind in ("tools", "logic", "Fifth"):
                job = t.job(k, kind)
                self.assertEqual(jobs.count(job), 1)
                self.assertIn(t.STUDIES[k].DONE, job.requires)
        self.assertIn(
            t.mix.b.fifth.marker("teacher", 768), t.job("combined", "Fifth").requires
        )
        self.assertRaises(ValueError, t.marker, "removed", "Fifth")
