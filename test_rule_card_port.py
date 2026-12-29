"""Confirm that the two halves of the signed intervention stay separate."""

from unittest import TestCase, skipIf
from unittest.mock import patch

import rule_anchor_trial as t
import rule_card_port as p
import rule_card_port_report as report
import rule_product_digits as products
from test_rule_card_contrast import cases, torch


class Port(TestCase):
    def test_matched_recipients_and_baselines(self):
        self.assertEqual(len(set(p.ARMS)), 10)
        for study in p.STUDIES:
            self.assertIn(p.src.DONE, study.job().requires)
            for arm in study.ARMS:
                self.assertIs(products.study(arm), study)
                self.assertEqual(t.family(arm), (study, study.reset))
                self.assertEqual(study.model(arm), p.old.model(study.PARENT))
                self.assertIn(study.PARENT, study.CONTROLS[arm])
                self.assertIn(p.SOURCE, study.CONTROLS[arm])
                self.assertIn(
                    t.marker(study.PARENT, "direct"), t.job(arm, "direct").requires
                )
            self.assertEqual(t.family(study.reset), (study, study.reset))
            self.assertRaises(ValueError, study.path, p.SOURCE)
        self.assertRaises(ValueError, p.Study, p.src.PARENT)

    def test_different_openings_at_equal_total(self):
        first = {k: cases({0, 1, 2, 3}) for k in p.src.PANELS}
        second = {**first, p.src.PANELS[0]: cases({0, 1, 3, 5})}
        self.assertEqual(
            report.pooled(first, second), [7, 0, 1, 9, 1, 0, 16, 0, 1, 1, 1, 0]
        )

    @skipIf(torch is None, "needs torch")
    def test_recover_exported_rank_and_detect_collateral_change(self):
        params = [(torch.ones(4, n), torch.ones(3, 4)) for n in (8, 6, 8)]
        a, w = torch.arange(6.0), torch.arange(3.0)
        with patch.object(p.old.r.a, "SITES", [0, 22, 25]):
            edited = p.c.extend(params, a, w, site=p.SITE)
            self.assertEqual(
                p.describe(p.extra(edited, params), (a, w)), p.describe((a, w), (a, w))
            )
            for i, j in ((0, 1), (1, 0), (2, 1)):
                edited[i][j][0, 0] += 1
                self.assertRaises(ValueError, p.extra, edited, params)
                edited[i][j][0, 0] -= 1

    @skipIf(torch is None, "needs torch")
    def test_hybrids_and_reverse(self):
        a, w = torch.arange(6.0), torch.arange(3.0)
        x, y = -a, w.flip(0)
        expected = [(a, w), (x, w), (a, y), (x, y), (a, -w)]
        combos = p.combinations((a, w), (x, y))
        for pair, check in zip(combos, expected, strict=True):
            self.assertEqual(list(map(p.stamp, pair)), list(map(p.stamp, check)))
        self.assertAlmostEqual(p.describe((a, w), (x, y))[0], -1)
        self.assertRaises(ValueError, p.combinations, (a, w), (w, x))
