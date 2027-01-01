"""Controlled cases for the teacher coverage comparison."""

from unittest import TestCase

import dense_three_coverage as c
from test_dense_three_factor import examples


class CoverageTests(TestCase):
    def test_training_uses_teacher_reply_and_known_instruction(self):
        import numpy as np

        qs, rows = examples()
        y = c.supervision(qs, rows)
        np.testing.assert_array_equal(y, c.m.targets(qs, rows)[:, [1, 3, 4]])
        rows[0][1] = "NO"
        altered = c.supervision(qs, rows)
        self.assertEqual(altered[0, 0], -y[0, 0])
        np.testing.assert_equal(y[:, 1:], altered[:, 1:])
        self.assertRaises(ValueError, c.supervision, qs, rows[::-1])
        rows[0][3] = False
        self.assertRaises(ValueError, c.supervision, qs, rows)

    def test_ordering_and_threshold_are_different(self):
        qs, rows = examples()
        p = c.supervision(qs, rows)
        self.assertEqual(c.measure(qs, p)["test"], [24, 24, 24, 12, 24, 6])
        p[:, 0] += 2
        self.assertEqual(c.measure(qs, p)["test"], [12, 24, 24, 12, 12, 0])
        p[:, 0] = 0
        self.assertEqual(c.measure(qs, p)["test"], [0, 24, 24, 0, 0, 0])
        self.assertRaises(ValueError, c.measure, qs, p[:-1])
        self.assertRaises(ValueError, c.measure, qs[:-1], p[:-1])

    def test_edit_preserves_common_offset_and_unrelated_tensors(self):
        import numpy as np

        w = c.w
        idx = [0, 1, 2, 3]
        old = {w.D: np.ones(2)}
        for k in (w.G, w.U):
            old[k + w.A] = np.ones((4, 3), dtype="<f2")
            old[k + w.B] = np.eye(4, dtype="<f2")
        orig = np.zeros((3, 3))
        result = c.update(old, orig, np.eye(3), np.array([1, 2, 4]), idx)
        np.testing.assert_array_equal(result[w.U + w.A], [[3, 1, 1]] * 4)
        np.testing.assert_array_equal(
            result[w.G + w.A], [[1, 2, 1.5], [1, 0, 0.5], [1, 2, 0.5], [1, 0, 1.5]]
        )
        np.testing.assert_array_equal(result[w.G + w.A].mean(axis=0), [1, 1, 1])
        self.assertIs(result[w.D], old[w.D])
        self.assertTrue((old[w.U + w.A] == 1).all())
        self.assertRaises(ValueError, c.update, old, orig, orig, np.zeros(3), idx)
        self.assertRaises(ValueError, c.update, old, orig, orig, np.ones(3), idx[::-1])
