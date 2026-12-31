import unittest
from itertools import chain

import dense_response_report as report

fit, trial, parcels = report.fit, report.run, report.parcels


class PairedTransferTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Numerical tests run in the offline study image")
        self.np = np

    def test_interaction_removes_individual_effects(self):
        np = self.np
        context, item, value, other, word = np.indices(fit.SHAPE)
        comparison = (value - 2) * (1 - 2 * word)
        stray = (2 * other - 1) * word * value
        effects = 3 * value + 4 * word + stray + item * context
        np.testing.assert_allclose(fit.interaction(effects), 0)
        np.testing.assert_allclose(
            fit.interaction(effects + comparison), comparison[:, :, :, :1]
        )
        self.assertTrue(
            np.array_equal(
                fit.interaction(comparison), fit.interaction(comparison[:, :, :, ::-1])
            )
        )

    def test_symmetric_controls_and_full_teacher(self):
        np = self.np
        rng = np.random.default_rng(50)
        original = rng.normal(size=fit.SHAPE)
        wide = rng.normal(size=fit.SHAPE)
        truth = np.ones(fit.SHAPE)
        truth[..., 1] = -1
        a = fit.targets(original, wide, truth).reshape(*fit.SHAPE, -1)
        mix, bias, reverse, full, hard = [a[..., i] for i in range(5)]
        np.testing.assert_allclose((mix + reverse) / 2, bias, atol=1e-12)
        np.testing.assert_allclose(
            fit.interaction(original + mix), fit.interaction(wide), atol=1e-12
        )
        np.testing.assert_allclose((original + mix).mean((2, 3, 4)), 0, atol=1e-12)
        np.testing.assert_allclose(original + full, wide, atol=1e-12)
        np.testing.assert_allclose(original + hard, 3 * truth)
        truth[0, 0, 0, 1, 1] = 1
        with self.assertRaises(ValueError):
            fit.targets(original, wide, truth)

    def test_constrained_solution(self):
        np = self.np
        rng = np.random.default_rng(14)
        features = rng.normal(size=(16, 64))
        guards = rng.normal(size=(12, 64))
        target = rng.normal(size=(16, 5))
        w = fit.solve(features, guards, target)
        self.assertLess(np.max(abs(guards @ w)), 1e-5)
        self.assertLess(
            np.linalg.norm(features @ w - target), 0.3 * np.linalg.norm(target)
        )
        with self.assertRaises(ValueError):
            fit.solve(features[:-1], guards, target)


class IndependentChecks(unittest.TestCase):
    def test_domain_shifts_and_strict_pairs(self):
        items = list(parcels.cases())
        self.assertEqual(len(items), 288)
        self.assertEqual(len({q["user"] for q in items}), 288)
        self.assertTrue(
            {q["user"] for q in items}.isdisjoint(
                q["user"] for q in trial.check.cases()
            )
        )
        self.assertTrue(
            {q["user"] for q in items}.isdisjoint(
                q["user"] for q in fit.cap.cases.training()
            )
        )
        rows = []
        for q in items:
            self.assertIn("2011-", q["user"])
            self.assertIn("kg", q["user"])
            self.assertLess(q["value"], 50)
            self.assertEqual(
                q["gold"] == "YES", (q["step"] > 0) == (" over " in q["user"])
            )
            rows.append([f"{q['gold']} {q['card']} {q['value'] / 10:.1f}", 10, True])
        result = parcels.assess(rows, 24)
        for form in parcels.training.FORMS:
            self.assertEqual(len(report.pair_hits(result[form])), 48)
        rows[1][2] = False
        rows[2][0] = "YES 000 1.2"
        result = parcels.assess(rows, 24)
        self.assertEqual(
            [len(report.pair_hits(result[a])) for a in parcels.training.FORMS],
            [48, 47, 47],
        )
        self.assertEqual(len(result["groups"]), 11)
        with self.assertRaises(ValueError):
            parcels.assess(rows[:-1], 24)

    def test_game_format_is_diagnostic_only(self):
        data = {
            "rows": [{"done": True}],
            "games": [
                {"moves": "AB", "done": True, "correct": False, "final": "A B C"},
                {"moves": "BC", "done": True, "correct": False, "final": "CAB"},
                {"moves": "BC", "done": True, "correct": True, "final": "ABC"},
                {"moves": "A", "done": False, "correct": False},
            ],
        }
        self.assertEqual(
            report.game_stats(data, [("ABC", "123", "123")] * 4), [1, 3, 1, 2, 3]
        )

    def test_donor_uses_the_wide_deployment(self):
        reference = report.reference
        work = reference.job()
        stage = reference.combined()
        self.assertIn(reference.NAME, stage.ARMS)
        self.assertEqual(stage.marker(reference.NAME), work.marker)
        self.assertIn(
            fit.cap.models(fit.cap.WIDE)[2].marker(
                fit.cap.WIDE, trial.check.JOINT, trial.t.BOUND
            ),
            work.requires,
        )
        self.assertEqual(
            stage.marker(trial.check.TEACHER),
            trial.check.stage().marker(trial.check.TEACHER),
        )
        for name in trial.fresh().ARMS:
            self.assertEqual(stage.marker(name), trial.fresh().marker(name))
            self.assertNotEqual(stage.marker(name), work.marker)

    def test_job_identity_and_rollback(self):
        panels = (*trial.t.PANELS, trial.PLAY)
        work = list(
            chain(
                fit.jobs(),
                trial.heldout(),
                parcels.jobs(),
                *(trial.jobs(panel) for panel in panels),
            )
        )
        self.assertEqual(len(work), 67)
        needs = {w.marker: w.requires for w in work}
        self.assertEqual(len(work), len(needs))
        self.assertEqual(len(work), len({w.key for w in work}))
        self.assertNotIn("parcel-teacher", {w.key for w in work})
        for k in fit.FILES:
            self.assertIs(trial.stage(k).action, fit.cap.models(k)[2])
            for panel in panels:
                marker = trial.stage(k).marker
                for arm in fit.RULES:
                    self.assertIn(
                        marker(k, arm, panel), needs[marker(k, fit.RESET, panel)]
                    )
            for check in (trial.fresh(), parcels.stage()):
                rollback = check.marker(f"{k}-{fit.RESET}")
                for a in (trial.check.JOINT, *fit.RULES):
                    self.assertIn(check.marker(f"{k}-{a}"), needs[rollback])
            self.assertEqual(
                trial.fresh().marker(k + "-joint"),
                trial.check.stage().marker(k + "-joint"),
            )
            self.assertNotEqual(
                trial.fresh().marker(k + "-joint"), parcels.stage().marker(k + "-joint")
            )
