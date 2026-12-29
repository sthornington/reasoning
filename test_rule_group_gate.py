"""Regression tests for frozen layer interventions at fixed storage."""

from unittest import TestCase
from unittest.mock import patch

import rule_group_gate as g
import rule_group_gate_report as report


def answers(*lost, margin=1.0):
    rows = {k: [[margin, True] for _ in range(n)] for k, n in g.mix.SIZES.items()}
    for k, i in lost:
        rows[k][i] = [-1.0, False]
    return rows


def interventions():
    base = answers(("product", 0), ("product", 2))
    a = answers(("product", 0))
    b = answers(("product", 2))
    c = answers(("product", 2), ("logic", 0))
    return {
        "base": base,
        "effects": {
            "22": {"joint": a, "isolated": a},
            "15": {"joint": c, "isolated": b},
            "1": {"joint": answers(), "isolated": base},
        },
    }


class Gate(TestCase):
    def test_keep_each_pair(self):
        before = answers(("measured", 4), ("ordering", 3))
        after = answers(("found-other", 7), margin=10.0)
        self.assertGreater(g.score(after), g.score(before))
        self.assertFalse(g.improves(before, after))
        self.assertFalse(g.improves(after, after))
        self.assertTrue(g.improves(before, answers()))
        self.assertTrue(g.improves(answers(), answers(margin=3)))
        self.assertFalse(g.improves(answers(margin=5), answers(margin=6)))

    def test_holdout_follows_locked_choices_even_if_they_fail(self):
        sites = [22, 15, 1]
        train = interventions()
        chosen, final = g.decisions(train, sites)
        self.assertEqual(chosen["joint"], [1, 22])
        self.assertEqual(chosen["isolated"], [15, 22])
        self.assertEqual(len(set(chosen["shuffle"])), 2)
        self.assertEqual(final, answers())
        check = interventions()
        check["effects"]["1"]["joint"] = answers(("measured", 4), ("ordering", 1))
        with patch.object(g, "improves", side_effect=AssertionError("held-out fit")):
            actual, held = g.decisions(check, sites, chosen)
        self.assertEqual(actual, chosen)
        self.assertEqual(held, check["effects"]["1"]["joint"])
        lines = list(report.effects({"choices": chosen, "check": check}, sites))
        self.assertIn("| joint | 1 | 1 | 55 | 54 | 1 | 2 | 0 |", lines)

    def test_reject_changed_mask_or_truncated_observation(self):
        sites = [22, 15, 1]
        survey = interventions()
        chosen, _ = g.decisions(survey, sites)
        self.assertRaises(
            ValueError, g.decisions, survey, sites, dict(chosen, shuffle=[])
        )
        bad = interventions()
        bad["effects"]["22"]["isolated"] = answers()
        self.assertRaises(ValueError, g.decisions, bad, sites)
        bad = interventions()
        bad["effects"]["15"]["joint"]["logic"].pop()
        self.assertRaises(ValueError, g.decisions, bad, sites)
        self.assertRaises(ValueError, g.decisions, survey, sites[:-1])
        self.assertRaises(ValueError, g.select, sites, [22, 22], [])
        self.assertRaises(ValueError, g.select, sites, [], [2])

    def test_scheduled_after_relevant_artifacts(self):
        import campaign
        from rule_anchor_trial import family
        from rule_product_alone import jobs
        from rule_product_digits import study

        work = list(campaign.sequence_jobs())
        for s in g.STUDIES:
            found = [i for i, x in enumerate(work) if x.marker == s.DONE]
            self.assertEqual(len(found), 1)
            self.assertLess(
                next(i for i, x in enumerate(work) if x.marker == s.source.DONE),
                found[0],
            )
            for arm, job in zip(s.ARMS, jobs(s.ARMS), strict=True):
                self.assertEqual(family(arm), (s, s.reset))
                self.assertIs(study(arm), s)
                self.assertIn(s.DONE, job.requires)
                self.assertLess(
                    found[0],
                    next(i for i, x in enumerate(work) if x.marker == job.marker),
                )
