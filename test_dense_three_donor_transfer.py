"""Check sign conventions, protected projection, fresh inputs and matched controls."""

import unittest
from itertools import pairwise

import numpy as np

import dense_three_donor_trial as trial
from dense_three_donor import NATIVE, RESTORE, SITE

fit = trial.fit
teacher, transfer = fit.teacher, fit.transfer


class TransferTests(unittest.TestCase):
    def test_paired_problem_resampling(self):
        from dense_three_donor_report import paired_interval

        qs = trial.fresh.questions()
        target = {(q.group, q.code) for q in qs}
        self.assertEqual(len(target), 288)
        self.assertEqual(
            paired_interval(qs, target, set(), target, 100), (100, 100, 100)
        )
        self.assertEqual(paired_interval(qs, target, target, target, 100), (0, 0, 0))
        affected = {k for k in target if k[0].endswith("-parcel-2")}
        self.assertEqual(len(affected), 9)
        change, low, high = paired_interval(qs, target, affected, set(), 500)
        self.assertEqual(change, -3.125)
        self.assertEqual(high, 0)
        self.assertLess(low, change)
        self.assertEqual(
            (change, low, high), paired_interval(qs[::-1], target, affected, set(), 500)
        )
        with self.assertRaises(ValueError):
            paired_interval(qs, set(), target, target)

    def test_right_does_not_depend_on_convention_or_answer_key(self):
        qs = teacher.questions()
        out = np.array(
            [(2 * q.direction - 1) * (2 * q.side - 1) * 2 + 0.15 for q in qs]
        )
        scores = {NATIVE: out, RESTORE: out, str(SITE): out[np.arange(len(qs)) ^ 1]}
        full = teacher.data.questions(teacher.data.TRAIN)
        alternate = [q._replace(answer="unknown") for q in qs]
        labels = transfer.targets(full, alternate, scores)
        gold = np.array([(2 * q.side - 1) * 2 for q in full])
        np.testing.assert_allclose(labels[:, 0], gold)
        np.testing.assert_allclose(labels[:, 1], gold)
        np.testing.assert_allclose(labels[:, 3], gold)
        self.assertEqual((labels[:, 2] * gold > 0).sum(), len(gold) // 2)
        # Invert the teacher while leaving the correct task answers unchanged.
        inverted = {k: -v for k, v in scores.items()}
        np.testing.assert_array_equal(transfer.targets(full, qs, inverted), -labels)
        # If an intervention leaves the teacher alone, it provides no target.
        idle = {**scores, str(SITE): out}
        self.assertFalse(any(transfer.votes(qs, idle, str(SITE)).values()))
        self.assertRaises(ValueError, transfer.targets, full, qs, idle)

    def test_projection_respects_a_dependent_basis(self):
        rng = np.random.default_rng(712)
        inputs = rng.normal(size=(24, 18))
        guard = np.tile(np.eye(18)[:5], (2, 1))
        desired = np.tile(inputs[:, :1], (1, 4))
        prior = rng.normal(size=len(inputs))
        change, target, rank = transfer.solve(inputs, prior, guard, desired)
        self.assertEqual(rank, 5)
        np.testing.assert_allclose(guard @ change[:, :3], 0, atol=1e-8)
        self.assertGreater(np.linalg.norm(guard @ change[:, 3]), 0.1)
        np.testing.assert_allclose(
            np.linalg.norm(target, axis=0), np.linalg.norm(prior)
        )
        self.assertRaises(
            ValueError, transfer.solve, inputs, prior, np.eye(18), desired
        )

    def test_fresh_prompts_are_independent(self):
        questions = trial.fresh.questions()
        self.assertEqual(len(questions), 1152)
        self.assertEqual(len(teacher.data.logic.profile.indices(questions)), 288)
        for split in teacher.data.SEEDS:
            prior = {q.prompt for q in teacher.data.questions(split)}
            self.assertFalse(prior & {q.prompt for q in questions})
        self.assertNotEqual(teacher.ROOT, trial.control.ROOT)
        self.assertIn(fit.READY, trial.fresh.job().requires)
        self.assertEqual(trial.fresh.reference().DEST, trial.fresh.REF)
        self.assertEqual(trial.fresh.reference().LIMIT, 24)

    def test_support_and_rollback(self):
        self.assertIn(teacher.READY, fit.job().requires)
        self.assertIn(fit.guard.READY, fit.job().requires)
        self.assertNotEqual(fit.guard.READY, fit.capture.READY)
        self.assertEqual(fit.guard.recorder().N, 1128)
        self.assertEqual(fit.capture.N, 1152)
        self.assertEqual(trial.stage().sessions().ORDER, trial.ORDER)
        self.assertEqual(trial.head(trial.SELF), trial.control.gain.HEAD)
        for arm in fit.ORDER:
            self.assertEqual(trial.head(arm), trial.control.prior.HEAD)
        for panel in trial.PANELS:
            jobs = list(trial.jobs(panel))
            self.assertEqual(len(jobs), 7)
            self.assertEqual(jobs[-1].marker, trial.stage().marker(panel, fit.RESET))
            self.assertIn(fit.READY, jobs[0].requires)
            for a, b in pairwise(jobs):
                self.assertIn(a.marker, b.requires)

    def test_stability_excludes_ties_and_direction_changes(self):
        import dense_three_donor_report as report

        before = [-2, 1, -1, 0, 1, -2, 1, 1, -2, 2]
        restored = [-1, 2, -1, 2, -1, -2, 1, 1, -2, 1]
        ids = report.stable_pairs(before, restored)
        self.assertEqual(ids, [0, 8])
        intervention = [2, -1, 1, -1, -1, 1, 1, 1, 1, 0]
        self.assertEqual(report.flipped(before, intervention, ids), 1)
        self.assertRaises(ValueError, report.stable_pairs, before, before[:-1])
        self.assertEqual(report.reader().trial.ARMS[trial.CROSS], trial.ORDER)
        self.assertIn(trial.fresh.REF, set(report.milestones()))
        self.assertIsNot(report.reader().trial, trial.control)
