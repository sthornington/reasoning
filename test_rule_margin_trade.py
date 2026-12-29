from unittest import TestCase
from unittest.mock import patch

import rule_margin_trade as t
from rule_margin_trade_report import concordance


class BudgetTrade(TestCase):
    def test_widths_are_balanced_and_keep_the_partial_group_out(self):
        with (
            patch.object(t.b.anchor, "SITES", [0, 1, 2, 3, 4, 9, 11]),
            patch.object(t.b.cut, "COUNT", 8),
        ):
            original = [[7] if j < 9 else [] for j in range(13)]
            path = [[*range(3), 7] if j < 9 else [0, 1, 7] for j in range(13)]
            pay = {str(i): [2, 3, 4] for i in range(9, 13)}
            paid = t.charge(original, path, pay)
            choices = t.pool(original)
            self.assertEqual(len(choices), 60)
            seen = set()
            for ids in choices:
                mask = t.layout(original, paid, ids)
                seen.add(t.digest(mask))
                for group in (range(13), t.b.anchor.SITES):
                    self.assertEqual(
                        sum(len(path[i]) for i in group),
                        sum(len(mask[i]) for i in group),
                    )
                self.assertTrue(all(row[-1] == 7 for row in mask))
            self.assertEqual(len(seen), 60)
            self.assertRaises(ValueError, t.layout, original, paid, [0, 1, 2, 3])
            self.assertRaises(
                ValueError, t.charge, original, path, {**pay, "9": [1, 3, 4]}
            )

    def test_budget_payments_use_only_survivors(self):
        path = [[0, 1, 7] for _ in range(6)]
        with (
            patch.object(t.b.anchor, "SITES", [0, 1, 2]),
            patch.object(t.b.cut, "COUNT", 8),
            patch.object(t.s, "weights", return_value=[1.0]),
        ):
            signals = [[[[0, 0, 1, 2, 3, 4, 5, 0], [0] * 8]] for _ in range(6)]
            pay = t.payment([[] for _ in path], path, signals)
            self.assertEqual(pay, {str(i): [2, 3, 4] for i in [0, 1, 3, 4]})

    def test_predict_effect_in_both_directions(self):
        ref = {"a": [[3.0, True], [-1.0, False]]}
        paid = {"a": [[1.0, True], [0.0, True]]}
        probes = {"2": {"a": [[8.0, 5.0, 4.0, True], [0.0, -2.0, -3.0, False]]}}
        self.assertEqual(
            t.forecast(paid, ref, probes, [2], 1), {"a": [[2.0, True], [-2.0, False]]}
        )
        self.assertEqual(
            t.forecast(paid, ref, probes, [2], -1), {"a": [[0.0, False], [2.0, True]]}
        )

    def test_minimum_precedes_the_average(self):
        panel = {k: [[1.0, True] for _ in range(n)] for k, n in t.mix.SIZES.items()}
        base = t.hits(panel)
        self.assertEqual(t.score(base, panel)[:2], [1, 1])
        panel["riddle"][0] = [-1.0, False]
        a = t.score(base, panel)
        self.assertEqual(a[0], 0.75)
        panel["riddle"][0] = [1.0, True]
        for j in range(12):
            panel["found"][j] = [-1.0, False]
        b = t.score(base, panel)
        self.assertGreater(b, a)
        self.assertLess(b[2], a[2])
        self.assertRaises(ValueError, t.score, {**base, "product": set()}, panel)

    def test_rank_tie(self):
        scores = {k: [[0, 0, 0]] * 60 for k in t.METHODS[:3]}
        scores["restore"][8] = [1, 1, 1]
        self.assertEqual(t.winners(scores)["restore"], 8)
        self.assertEqual(t.winners(scores)["joint"], 0)
        self.assertEqual(t.winners(scores), t.winners(scores))
        self.assertEqual(concordance([1, 1, 3], [3, 0, 1]), (1, 1, 1))
        self.assertEqual(concordance([1, 2, 3], [3, 3, 3]), (0, 0, 0))

    def test_coverage(self):
        import rule_anchor_trial as trial
        import rule_product_alone as products
        import rule_transfer_work as work

        for arm in t.ARMS:
            self.assertEqual(trial.family(arm), (t, t.reset))
            self.assertIn(t.DONE, next(products.jobs([arm])).requires)
            self.assertIn(work.marker(t.PARENT), work.job(arm).requires)
