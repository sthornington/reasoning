from unittest import TestCase

import campaign
import rule_anchor_trial as trial
import rule_budget_panel as panel
import rule_compact as c
import rule_compact_math as m
import rule_compact_report as report
import rule_product_alone as products
import rule_transfer_work as work


class Replicate(TestCase):
    def test_replay_schedule(self):
        jobs = list(campaign.sequence_jobs())
        markers = [j.marker for j in jobs]
        self.assertEqual(len(set(markers)), len(markers))
        self.assertIn(c.SOURCE.DONE, c.job().requires)
        self.assertIn(c.DONE, m.job().requires)
        self.assertEqual(m.PARENT, c.ARMS[0])
        self.assertEqual(set(m.ARM), set(m.g.ARMS))
        self.assertEqual(len({*m.ARMS, *c.ARMS}), 7)
        for study in (c, m):
            start = markers.index(study.DONE)
            for arm in study.ARMS:
                self.assertEqual(trial.family(arm), (study, study.reset))
                self.assertEqual(products.paths(arm), work.files(arm))
                self.assertEqual(study.model(arm), c.SOURCE.model(c.PARENT))
                for marker in (
                    products.marker(arm),
                    work.marker(arm),
                    panel.marker(arm),
                    *(trial.marker(arm, key) for key in trial.PANELS),
                ):
                    self.assertGreater(markers.index(marker), start)
            for live in trial.live.PANELS:
                self.assertEqual(
                    {trial.marker(arm, live) for arm in study.ARMS}
                    - set(trial.job(study.reset, live).requires),
                    set(),
                )
        self.assertLess(
            markers.index(trial.marker(c.ARMS[0], "direct")), markers.index(m.DONE)
        )
        for key in m.ARMS:
            self.assertIn(work.marker(c.ARMS[0]), work.job(key).requires)

    def test_groups_exclude_new_wins_and_keep_ties(self):
        families = [{0, 1, 2}, {3, 4, 5}, {6, 7, 8}]
        counts = report.preservation(
            families, {0, 1, 2, 3, 4, 6}, {0, 1, 3, 6, 7, 8}, {1, 3, 4, 5, 6}
        )
        self.assertEqual(counts[:8], [6, 4, 4, 1, 1, 1, 1, 1])
        self.assertEqual(report.preservation(families, set(), {1}, {2})[-1], "–")
        self.assertRaises(ValueError, report.preservation, families, {1}, {11}, {1})
        self.assertRaises(
            ValueError, report.preservation, [{1, 2}, {2, 3}], {2}, {2}, {2}
        )

    def test_frozen_comparisons(self):
        self.assertEqual(c.PARENT, "group-small-paired")
        self.assertEqual(m.model(m.ARMS[0]), c.model(c.ARMS[0]))
        self.assertEqual(len(set(c.SITES["high"] + c.SITES["low"])), 8)
        self.assertTrue(set(c.SITES["high"] + c.SITES["low"]) <= set(m.g.anchor.SITES))
        self.assertRaises(ValueError, c.model, m.ARMS[-1])
        self.assertRaises(ValueError, m.model, c.ARMS[0])
        for arm in (*c.ARMS, *m.ARMS):
            self.assertNotIn(arm, work.COMPARE[arm])


class Outcomes(TestCase):
    def test_classification(self):
        import rule_protection_fate as f

        for case in ("invalid", "answer", "cutoff"):
            self.assertEqual(f.classify("missing", case), "stopped")
        self.assertEqual(f.classify("missing", "later"), "later")
        self.assertEqual(f.classify("judgment", "later"), "judgment")
        self.assertEqual(f.classify("detour", "source"), "detour")
        self.assertRaises(ValueError, f.classify, "minimal", "later")

    def test_original_successes_only(self):
        import rule_protection_fate as f

        prior = {0: "minimal", 1: "minimal", 2: "minimal", 3: "source"}
        edit = {0: "minimal", 1: "stopped", 2: "minimal", 3: "minimal"}
        control = {0: "source", 1: "minimal", 2: "judgment", 3: "source"}
        self.assertEqual(
            f.breakdown(prior, edit, control), [3, 2, 1, 0, 0, 1, 0, 0, 0, 1, 0]
        )
        self.assertRaises(ValueError, f.breakdown, prior, edit, {})
