"""The signed cost must match a real deletion before and after every swap."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np
import torch

import campaign
import capacity_live as live
import channel_joint as j
import channel_wide as wide


class ChannelInteractions(unittest.TestCase):
    def test_exact_swaps_with_and_without_sign_changes(self):
        rng = np.random.default_rng(106)
        x, w = rng.normal(size=(11, 13)), rng.normal(size=(9, 13))
        gram = (x.T @ x) * (w.T @ w)
        initial = np.arange(13) % 2 == 1
        for signs in (np.ones(13), rng.choice([-1, 1], size=13)):

            def cost(mask, signs=signs):
                return np.square((x[:, mask] * signs[mask]) @ w[:, mask].T).sum()

            drop, steps, start, end = j.improve(gram, initial, signs)
            self.assertTrue(steps)
            self.assertAlmostEqual(start, cost(initial))
            old = initial.copy()
            for i, k, delta in steps:
                new = old.copy()
                new[[i, k]] = [False, True]
                self.assertEqual(new.sum(), initial.sum())
                self.assertAlmostEqual(delta, cost(new) - cost(old))
                self.assertLess(delta, 0)
                for a, b in itertools.product(
                    np.flatnonzero(old), np.flatnonzero(~old)
                ):
                    alt = old.copy()
                    alt[[a, b]] = [False, True]
                    self.assertLessEqual(cost(new), cost(alt) + 1e-9)
                old = new
            self.assertAlmostEqual(end, cost(drop))
            self.assertEqual(
                j.replay(np.flatnonzero(~initial), steps, 13),
                np.flatnonzero(~drop).tolist(),
            )
            np.testing.assert_array_equal(initial, np.arange(13) % 2 == 1)
        self.assertRaises(ValueError, j.improve, gram, initial, np.zeros(13))
        self.assertRaises(ValueError, j.replay, [0, 1], [[1, 2, -1]], 4)

    def test_ranking_uses_true_physical_signs(self):
        # Deleting the two smallest columns loses a large positive contribution.
        # A larger, negative column cancels one of them.
        a = torch.ones(3, 4)
        w = torch.tensor([[1.0, 1.1, -1.2, 4.0]])
        ids, stats = j.plans(a, w, 2, 42)
        self.assertEqual(ids[j.BASE].tolist(), [2, 3])
        self.assertEqual(ids[j.JOINT].tolist(), [0, 3])
        for key in j.m.UNIFORM:
            cut = ids[key]
            actual = (a @ w.T - a[:, cut] @ w[:, cut].T).square().sum()
            self.assertAlmostEqual(stats[key]["actual"], float(actual), places=4)
            self.assertEqual(j.replay([2, 3], stats[key]["steps"], 4), cut.tolist())

    def test_deployment_jobs_and_dependencies(self):
        jobs = list(campaign.plan())
        build = j.job()
        self.assertEqual(jobs.count(build), 1)
        self.assertIn(j.m.DONE, build.requires)
        for mode in live.PANELS:
            for job in live.jobs(mode, j.m.UNIFORM):
                self.assertEqual(jobs.count(job), 1)
                self.assertLess(jobs.index(build), jobs.index(job))
                self.assertIn(j.DONE, job.requires)
                if mode != "direct":
                    self.assertIn(job.marker.with_name("direct.json"), job.requires)

    def test_control_precision_is_local_to_the_replay(self):
        original = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            with patch.object(
                j.d, "local_losses", side_effect=torch.get_float32_matmul_precision
            ):
                self.assertEqual(wide.prior_local(), "high")
            self.assertEqual(torch.get_float32_matmul_precision(), "highest")
            with (
                patch.object(j.d, "local_losses", side_effect=ValueError("control")),
                self.assertRaisesRegex(ValueError, "control"),
            ):
                wide.prior_local()
            self.assertEqual(torch.get_float32_matmul_precision(), "highest")
        finally:
            torch.set_float32_matmul_precision(original)

    def test_wide_reference_is_never_a_new_destination(self):
        plan = list(campaign.plan())
        paths = wide.paths()
        self.assertEqual(len(set(paths.values())), 3)
        self.assertEqual(paths[j.BASE], j.t.path(wide.cross.HI))
        self.assertNotIn(paths[j.BASE], {j.m.path(k) for k in j.m.ALL})
        self.assertEqual(set(wide.ROLES), set(j.m.UNIFORM))
        self.assertLess(plan.index(j.job()), plan.index(wide.job()))
        self.assertEqual(
            [v.marker for v in plan].count(live.fresh.marker(wide.cross.HI)), 1
        )
        for task in live.PANELS:
            for job in live.jobs(task, j.m.WIDE_JOINT):
                self.assertEqual(plan.count(job), 1)
                self.assertIn(wide.DONE, job.requires)
                self.assertGreater(plan.index(job), plan.index(wide.job()))

    def test_frozen_panel_shares_the_teacher_and_no_training_labels(self):
        jobs = list(campaign.plan())
        teacher = live.fresh.marker("teacher")
        markers = [job.marker for job in jobs]
        trials = list(live.jobs("fresh", j.m.ALL))
        self.assertEqual(len(j.m.CONSENSUS), 6)
        self.assertEqual(len(j.m.VOTE), 6)
        self.assertEqual(len(j.m.VERBS), 6)
        self.assertEqual(len(trials), 93)
        self.assertEqual(
            {trial.marker for trial in trials},
            {live.marker(key, "fresh") for key in j.m.ALL},
        )
        self.assertEqual(markers.count(teacher), 1)
        self.assertNotIn(teacher, j.job().requires)
        for task in trials:
            self.assertIn(teacher, task.requires)
            self.assertIn(live.fresh.INPUTS, task.requires)
            self.assertNotIn(live.repeat.INPUTS, task.requires)
            self.assertLess(markers.index(teacher), jobs.index(task))
            self.assertEqual(jobs.count(task), 1)
