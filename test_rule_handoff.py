from unittest import TestCase

import rule_handoff as h


class Handoff(TestCase):
    def test_complementary_success_is_not_conservation(self):
        import rule_handoff_report as report

        def flags(wins):
            return [[0, 0, j // 2 in wins] for j in range(8)]

        self.assertEqual(report.breakdown(flags({0, 3})), (1, 1, 0))
        self.assertEqual(report.breakdown(flags({0, 1})), (1, 1, 1))
        self.assertEqual(report.summary(flags({0, 2}), flags({1, 3})), [2, 2, 2, 0])
        self.assertAlmostEqual(
            report.agreement({1: 1, 2: 1, 3: 3}, {3: 1, 2: 3, 1: 3}), -1.0
        )

    def test_edits_preserve_total_and_adapted_groups(self):
        import rule_handoff_files as study

        sites = h.r.a.SITES
        drops = [0] * 26
        for adapted, a, b in ((True, 5, 6), (False, 3, 4)):
            ids = [i for i in reversed(range(26)) if (i in sites) == adapted]
            for i in ids[:a]:
                drops[i] = 18
            for i in ids[a : a + b]:
                drops[i] = 9
        score = {i: i for i in range(26)}
        payers = study.pool(drops, 9, True)[:4] + study.pool(drops, 9, False)[:2]
        plans = study.plan(drops, score, payers)
        self.assertRaises(ValueError, study.plan, drops, score, payers[:-1])
        for label in study.FIXED:
            self.assertEqual(sum(plans[label]), sum(drops))
            self.assertEqual(
                sum(plans[label][i] for i in sites), sum(drops[i] for i in sites)
            )
            self.assertEqual(sum(plans["unpaid-" + label]), 180)
        self.assertEqual([sum(plans[n]) for n in study.HALF], [117, 117])
        self.assertEqual(plans["depth-high"][-1], 0)
        self.assertEqual(plans["depth-low"][-1], 18)
        self.assertEqual(sum(plans["payment"]), 288)
        self.assertNotEqual(plans["half-low"], plans["half-high"])

    def test_exchange_aligns_decision_positions_across_length_change(self):
        import torch

        small = torch.arange(12).view(2, 3, 2).float()
        wide = small.clone()
        ix = torch.arange(2), torch.tensor([1, 2])
        wide[ix] += torch.tensor([[20.0, 30.0], [40.0, 50.0]])
        reference = small.clone()
        self.assertTrue(torch.equal(h.transplant(small, wide, ix, False), wide))
        swapped = h.transplant(small, wide, ix, True)
        self.assertEqual((swapped - small)[ix].tolist(), [[40.0, 50.0], [20.0, 30.0]])
        self.assertTrue(torch.equal(reference, small))
        self.assertTrue(torch.equal(swapped[:, 0], small[:, 0]))
        self.assertRaises(ValueError, h.transplant, small, wide[:, :2], ix, True)

    def test_complementary_orders_and_sign(self):
        drops = [9, 0] * 8 + [9, 9] + [18] * 8
        depths = h.boundaries(drops)
        self.assertEqual(len(depths), 19)
        table = {}
        for n in depths:
            prefix = h.join(drops, n, True)
            tail = h.join(drops, n, False)
            self.assertEqual([x + y for x, y in zip(prefix, tail, strict=True)], drops)
            table[str(n)] = {
                "Prefix": [[0, -sum(prefix), 0]],
                "Tail": [[0, -sum(tail), 0]],
            }
        scores = h.step_scores(table, drops)
        self.assertEqual(scores, {i: n for i, n in enumerate(drops) if n})
        self.assertEqual(sum(scores.values()), 234)
        self.assertRaises(ValueError, h.boundaries, drops[::-1])
        self.assertIn(h.f.DONE, h.job().requires)

    def test_terminal_state_can_be_replayed_without_a_decoder_layer(self):
        from types import SimpleNamespace

        import torch

        cache = [((torch.zeros(2, 2, 3),), {}) for i in range(2)]
        body = SimpleNamespace(layers=[None], norm=lambda x: x * 2)
        ix = torch.arange(2), torch.tensor([0, 1])
        changed = h.with_input(cache, 1, torch.ones(2, 2, 3))
        self.assertTrue(
            torch.equal(h.resume(body, changed, ix, 1), torch.full((2, 3), 2.0))
        )
        self.assertEqual(cache[1][0][0].sum(), 0)
        body.layers = [lambda x: x + 3]
        self.assertTrue(
            torch.equal(h.resume(body, cache, ix, 0), torch.full((2, 3), 6.0))
        )
        self.assertRaises(ValueError, h.resume, body, cache[:-1], ix, 0)
