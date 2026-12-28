"""Check the calibration's causal contrasts and artifact routing."""

import unittest

import layer_reserve as reserve
import lift_repair as r
import state_tools as tools


class TestRepair(unittest.TestCase):
    def test_calibration_split(self):
        train, test, _ = r.panels()
        self.assertEqual(len(train), 64)
        self.assertEqual(len(test), 32)
        for panel, n in ((train, 16), (test, 8)):
            prompt = [q.splitlines()[0] for _, q in panel[:n]]
            for j in range(n, len(panel), n):
                self.assertEqual(
                    prompt, [q.splitlines()[0] for _, q in panel[j : j + n]]
                )
        self.assertFalse(set(train) & set(test))

    def test_ridge_controls(self):
        import torch

        torch.manual_seed(6)
        x, reader, guards = torch.eye(10).split([6, 2, 2])
        a = torch.ones(2, 10)
        goal = 3 * torch.ones(6, 2)
        expected = (3 + r.RIDGE) / (1 + r.RIDGE)
        protected = r.RIDGE / (1 + r.RIDGE)
        for key in r.FILES:
            output = r.solve(a, x, reader, guards, goal, key)
            self.assertEqual(output.shape, a.shape)
            left = x @ output.T
            self.assertAlmostEqual(
                left[-1, 0].item(), 1 if key == "repair-keep" else expected, places=5
            )
            self.assertAlmostEqual(
                (reader @ output.T)[0, 0].item(),
                expected
                if key == "repair-flip"
                else 1
                if key == "repair-open"
                else protected,
                places=5,
            )
            self.assertAlmostEqual(
                left[0, 0].item(),
                protected if key == "repair-flip" else left[-1, 0].item(),
                places=5,
            )
            self.assertAlmostEqual(
                (guards @ output.T)[0, 0].item(),
                1 if key == "repair-open" else protected,
                places=5,
            )
            torch.testing.assert_close(
                output, r.solve(a, 2 * x, 2 * reader, guards, 2 * goal, key)
            )
            unequal = r.solve(a, 2 * x, 3 * reader, guards, 2 * goal, key)
            if key == "repair-flip":
                # The raw lookup target is exchanged before normalizing the
                # receiving equation. Its scale is now 2/3 of the old value.
                self.assertAlmostEqual(
                    (reader @ unequal.T)[0, 0].item(),
                    (2 + r.RIDGE) / (1 + r.RIDGE),
                    places=5,
                )
            else:
                torch.testing.assert_close(output, unequal)
        self.assertRaises(
            ValueError, r.solve, a, 0 * x, reader, guards, goal, "repair-keep"
        )
        self.assertRaises(
            ValueError, r.solve, a, x, reader[:1], guards, goal, "repair-open"
        )

    def test_matched_conditions(self):
        f, w = r.p.h.FACT[0], r.p.h.WEB[0]
        choices = [f] * 16 + [w] * 8 + [999] * 8
        self.assertEqual(r.summary(choices, {999}), [8, 8, 8, 8, 8])
        choices[0] = 999
        choices[9] = 999
        self.assertEqual(r.summary(choices, {999}), [7, 7, 8, 8, 6])
        self.assertRaises(ValueError, r.summary, choices[:30], {999})

    def test_deployment(self):
        self.assertEqual(len(list(reserve.jobs(r.FILES))), 4)
        self.assertEqual(len(list(tools.jobs("direct", r.FILES))), 4)
        for key in r.FILES:
            self.assertEqual(tools.adapter_files(key), (r.base.MODEL, r.path(key)))
            self.assertEqual(reserve.adapter_base(key), r.base.MODEL)
