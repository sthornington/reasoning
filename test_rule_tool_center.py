"""Test matched corrections, replay objectives, controls and packed scaling."""

from unittest import TestCase, skipIf
from unittest.mock import patch

import rule_tool_center as c
import rule_tool_center_report as report

try:
    import torch
except ImportError:
    torch = None


class ToolCenter(TestCase):
    def test_centers_and_controls(self):
        rows = [[x, 1, 1] for x in (0, -4, 10, 2)] * 12
        target = c.desired(c.gap.fit(rows))
        self.assertEqual(target, ([[2, -2, -6]] * 2 + [[-6, -2, 2]] * 2) * 12)
        self.assertEqual(len(target), 48)
        self.assertEqual(c.GUARDS, 392)

    def test_error_and_complete_displays(self):
        before = [[x, 1, 1] for x in (0, -4, 10, 2)] * 12
        ideal = [[x, 1, 1] for x in (2, -2, 4, -4)] * 12
        # The right tool beats its counterpart but loses to another action.
        actual = ideal.copy()
        actual[1] = [-2, -1, 0]
        actual[2] = [5, 1, 1]
        target = [v[0] for v in c.desired(c.gap.fit(before))]
        self.assertEqual(
            report.result(before, ideal, actual, target),
            [12, 12, 12, 11, 12, 11, 23, "+0.042", "0.021"],
        )
        self.assertRaises(ValueError, report.result, before, ideal, actual[:-1], target)
        self.assertRaises(ValueError, c.check_rows, [[0, 1, 0]] * 48)
        self.assertRaises(ValueError, c.check_rows, [[float("nan"), 1, 1]] * 48)

    @skipIf(torch is None, "needs torch")
    def test_residual_units_and_guards(self):
        x = torch.eye(5)
        scale = torch.tensor([3.0, 4.0, 2.0, 4.0])
        axis = torch.tensor([3.0, 4.0])
        shifts = c.desired((2, -6))[:4]
        rows = c.solve(x[:4], x[4:], shifts, scale, axis, ridge=1e-9)
        restored = (x[:4] @ rows.T) * axis.norm() / scale[:, None]
        torch.testing.assert_close(restored, torch.tensor(shifts, dtype=torch.float32))
        torch.testing.assert_close(x[4:] @ rows.T, torch.zeros(1, 3))
        self.assertRaises(ValueError, c.solve, x[:4], x[4:], shifts, scale, axis * 0)
        self.assertRaises(
            ValueError, c.solve, x[:4] * 0, x[4:] * 0, shifts, scale, axis
        )
        finite = c.solve(x[:4], x[:4], shifts, scale, axis)
        self.assertTrue(torch.isfinite(finite).all())

    @skipIf(torch is None, "needs torch")
    def test_rank_extension_preserves_old_update(self):
        a = torch.arange(20, dtype=torch.float16).reshape(4, 5)
        b = torch.arange(12, dtype=torch.float16).reshape(3, 4)
        row = torch.arange(5, dtype=torch.float32)
        direction = torch.tensor([0.0, 1.0, 0.0])
        with patch.object(c.old.r.a, "SITES", [2, c.SITE]):
            params = c.extend([(a, b), (a, b)], row, direction)
            self.assertEqual(params[1][0].dtype, torch.float16)
            self.assertEqual(params[1][0].shape, (5, 5))
            old = 2 * b.float() @ a.float()
            for i, (x, w) in enumerate(c.effective(params)):
                actual = 2 * w.float() @ x.float()
                torch.testing.assert_close(actual, old + i * direction[:, None] * row)
            self.assertRaises(ValueError, c.extend, [(a, b)], row, direction)
