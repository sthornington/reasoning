import unittest
from copy import deepcopy

import dense_pair_sweep as sweep


def observation():
    return [
        [sweep.YES if sign > 0 else sweep.NO, 0.0, sign * 2.0]
        for sign in [-1, 1, -1, 1, 1, -1, 1, -1]
    ]


def profile():
    return [{n: (0, 0, list(range(n))) for n in range(10, 33)} for _ in range(26)]


class PairedMaskStudy(unittest.TestCase):
    def test_measure_both_wordings_and_unrelated_value(self):
        rows = observation()
        perfect = sweep.measure(rows)
        self.assertEqual(perfect["pairs"], list(range(4)))
        self.assertEqual(
            (perfect["worst"], perfect["right"], perfect["flips"]), (2, 8, 0)
        )
        rows[0] = [sweep.YES, 1.0, 4.0]
        rows[3] = [88, 1.0, 2.0]
        measured = sweep.measure(rows)
        self.assertEqual(measured["pairs"], [1, 2])
        self.assertEqual(measured["worst"], 0.5)
        self.assertEqual(
            (measured["right"], measured["flips"], measured["other"]), (6, 1, 1)
        )
        with self.assertRaises(ValueError):
            sweep.measure(rows[1:])

    def test_exact_triplets_and_replay(self):
        masks = sweep.exploration(profile(), [23] * 26)
        self.assertEqual((len(masks), len(set(map(tuple, masks)))), (84, 80))
        for i in range(26):
            base = masks[1]
            more, less, only = masks[2 + 3 * i : 5 + 3 * i]
            self.assertEqual(sum(v.bit_count() for v in more), 257)
            self.assertEqual(sum(v.bit_count() for v in less), 263)
            self.assertEqual(sum(v.bit_count() for v in only), 3)
            self.assertEqual([a ^ b for a, b in zip(more, base, strict=True)], only)
        rows = [observation() for _ in masks]
        result = sweep.analyze(sweep.FIT, masks, 8, rows)
        self.assertEqual(len(result["scores"]), 26)
        for i in (-1, -2, -3, -4):
            altered = deepcopy(rows)
            altered[i][0][2] += 1.0
            with self.assertRaises(ValueError):
                sweep.analyze(sweep.FIT, masks, 8, altered)
        rows[1][0][2] = float("inf")
        with self.assertRaises(ValueError):
            sweep.analyze(sweep.FIT, masks, 8, rows)

    def test_equal_cost_in_both_allocations(self):
        scores = [
            {sweep.LOCAL: i, sweep.ISOLATED: -i, sweep.KL: i % 5} for i in range(26)
        ]
        shifts = sweep.trading(scores)
        self.assertEqual(shifts[sweep.INVERSE], shifts[sweep.ISOLATED])
        self.assertEqual(shifts, sweep.trading(scores))
        for rule, trade in shifts.items():
            self.assertEqual(trade[-1], 0)
            for part in sweep.plan.a.PARTS:
                self.assertEqual(sum(trade[i] for i in part), 0)
                self.assertEqual(
                    sum(abs(trade[i]) for i in part), 0 if rule == sweep.BASE else 12
                )
        layouts = {k: [23] * 26 for k in (sweep.plan.GUIDED, sweep.plan.PEAK)}
        masks = sweep.transfers(profile(), layouts, shifts)
        self.assertEqual(len(masks), 17)
        self.assertTrue(all(sum(w.bit_count() for w in m) == 260 for m in masks[1:-1]))
        shifts[sweep.LOCAL][25] = 1
        with self.assertRaises(ValueError):
            sweep.transfers(profile(), layouts, shifts)

    def test_margins_and_kl_have_separate_rankings(self):
        data = [{"worst": 1, "kl": 0} for _ in range(84)]
        data[2] = {"worst": 5, "kl": 4}
        data[3] = {"worst": -3, "kl": 2}
        data[4] = {"worst": 2, "kl": 1}
        first = sweep.differentials(data)[0]
        self.assertEqual(first[sweep.LOCAL], 4)
        self.assertEqual(first[sweep.KL], -1)
        self.assertEqual(first[sweep.ISOLATED], -1)

    def test_guard_distinguishes_top_tokens_and_divergence(self):
        rows = [observation() * 12 for _ in range(3)]
        for j in (11, 16, 84):
            rows[1][j] = [4, 1.0, 0.0]
        scores = sweep.analyze(sweep.GUARD, [[0], [4], [0]], 96, rows)["metrics"]
        self.assertEqual(scores[1], [46, 47, 1 / 16, 1 / 16, 0, 1 / 48])
        self.assertEqual(scores[0], scores[2])

    def test_protocol_and_job_identity(self):
        self.assertEqual(
            sweep.parse("RESULT 0 9 0 -2.5\nVERIFIED\n"), [[[9, 0.0, -2.5]]]
        )
        for bad in (
            "RESULT 0 9 0 -2.5",
            "RESULT 1 9 0 -2.5\nVERIFIED",
            "RESULT 0 9 0\nVERIFIED",
        ):
            with self.assertRaises(ValueError):
                sweep.parse(bad)
        build, fit, a, b, guard = list(sweep.jobs())
        self.assertIn(fit.marker, guard.requires)
        self.assertIn(build.marker, fit.requires)
        self.assertIn(fit.marker, a.requires)
        self.assertIn(fit.marker, b.requires)
        self.assertNotEqual(a.marker, b.marker)
        self.assertEqual(len({w.key for w in sweep.jobs()}), 5)
        text = sweep.instrument.source()
        self.assertIn("(!original || mask==0)", text)
        self.assertIn(f"double(out[{sweep.YES}])-double(out[{sweep.NO}])", text)
