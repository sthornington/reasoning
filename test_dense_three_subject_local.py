import unittest

import numpy as np

import dense_three_subject_report as report

m = report.local
cap = m.cap


class StateTests(unittest.TestCase):
    def test_capture_positions(self):
        rows = cap.selected()
        self.assertEqual(len(rows), 1536)
        self.assertEqual(len(set(rows)), 1536)
        self.assertTrue(all(i & 4 for _, i in rows))
        self.assertEqual(rows[:2], [(0, 4), (0, 5)])
        self.assertEqual(rows[768], (0, 1924))
        self.assertEqual(rows[960], (0, 1540))
        self.assertEqual(rows[1152], (1, 4))
        src = cap.program(cap.cap.runner.LOGIC)
        self.assertIn("const auto &x=bridge.cache[1]", src)
        self.assertIn("x[j][6*i+3]", src)
        self.assertLess(27 * 6 + 3, 176)

    def test_local_causality(self):
        rng = np.random.default_rng(2783)
        local = rng.normal(size=(4, 32, 28))
        q = rng.normal(size=(4, 32, 4))
        before = m.features(local, q, m.BEFORE)
        now = m.features(local, q, m.CURRENT)
        np.testing.assert_array_equal(before[:, :, 28:], now[:, :, 28:])
        np.testing.assert_array_equal(before[:, 0, :28], 0)
        np.testing.assert_array_equal(before[:, 1:, :28], now[:, :-1, :28])
        local[:, 8:, :] += 3.0
        np.testing.assert_array_equal(
            before[:, :9, :], m.features(local, q, m.BEFORE)[:, :9, :]
        )
        self.assertFalse(
            np.array_equal(now[:, 8, :], m.features(local, q, m.CURRENT)[:, 8, :])
        )
        with self.assertRaises(ValueError):
            m.features(local, q, "later")

    def test_conditions(self):
        sample = {a: [[115, 98, 77, 21, 38, 44, 40, 58]] * 2 for a in m.p.ORDER}
        out = report.states({k: {"rows": sample} for k in m.TIMINGS})
        self.assertIn(
            "| before | combined | Initial | 115 | 98 | 77 | 21 | 38 | 44 | 40 | 58 |",
            out,
        )
        for c in m.f.CUTS:
            self.assertIn(m.p.marker(c), cap.job(c).requires)
            self.assertIn(cap.marker(c), m.job(c).requires)
            self.assertIn(m.marker(c), set(report.milestones()))
