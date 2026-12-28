"""Test crossed interventions on the final projection and independent deployments."""

import unittest

import torch

import web_exchange as w


class WebChoice(unittest.TestCase):
    def test_pair_delta(self):
        original = torch.tensor([[1.0], [3.0], [5.0], [7.0]])
        changed = torch.tensor([[3.0], [6.0], [2.0], [8.0]])
        self.assertEqual(
            w.transplant(original, original, changed).tolist(),
            [[4.0], [5.0], [6.0], [4.0]],
        )
        self.assertRaises(
            ValueError, w.transplant, original[:-1], original[:-1], changed[:-1]
        )

    def test_same_shift_both_states(self):
        def scores(a, b):
            return [[a, True], [b, False]] * 24

        panel = {
            w.s.BASE: scores(1, -2),
            w.EARLY: scores(3, -1),
            w.LATE: scores(5, 2),
            w.BOTH: scores(8, 2),
            "base-paired": scores(5, 2),
            "early-paired": scores(6, 4),
        }
        shifts, tests = w.deltas(panel)
        self.assertEqual(shifts, ([2, 1], [4, 4], [7, 4], [1, -1]))
        self.assertEqual(tests, [(4, 4, 0, 0), (4, 4, 2, -2)])
        panel[w.LATE].pop()
        self.assertRaises(ValueError, w.deltas, panel)

    def test_prior_and_order(self):
        import campaign

        by_id = {j.key: i for i, j in enumerate(campaign.plan())}
        for k in (w.EARLY, w.LATE):
            self.assertEqual(w.t.receipt(k), w.DONE)
            for name in (
                "state-tool-direct",
                "independent-direct",
                "independent-deliberating",
                "work-repeat",
                "layer-reserve",
            ):
                self.assertLess(by_id[w.job().key], by_id[name + "-" + k])
        self.assertLess(by_id["preserve-14B"], by_id[w.job().key])
        self.assertLess(by_id["trajectory-14"], by_id["argument-14-14B"])
        self.assertLess(by_id["trajectory-14"], by_id["argument-14-8B"])
