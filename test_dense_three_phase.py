"""Controls for opening-role invariance and the signed stage correction."""

from itertools import pairwise
from unittest import TestCase

import numpy as np

import dense_three_phase_report as study

f = study.fit
z = study.trial


class Phase(TestCase):
    def test_roles(self):
        scores = np.random.default_rng(10).normal(size=(3, 6, 3))
        target = f.targets(scores, 2)
        np.testing.assert_allclose(target[:, :2, 0], 0)
        np.testing.assert_allclose(target[:, 2:, 0], -1)
        np.testing.assert_allclose(target[:, 2:, 1:], 0)
        np.testing.assert_allclose(target[:, :, 1:].sum(axis=2), 0, atol=1e-12)
        corrected = scores[:, :2] + target[:, :2, 1:]
        np.testing.assert_allclose(
            np.diff(corrected, axis=2),
            np.broadcast_to(np.diff(scores[:1, :2], axis=2), (3, 2, 2)),
        )
        with self.assertRaises(ValueError):
            f.targets(scores, 6)

    def test_protection(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(8, 15))
        guard = rng.normal(size=(3, 15))
        goal = rng.normal(size=(8, 4))
        result = f.learn(x, guard, goal)
        for change in result.values():
            np.testing.assert_allclose(guard @ change, 0, atol=1e-10)
        np.testing.assert_allclose(result[f.ALIGN].sum(axis=1), 0, atol=1e-10)
        np.testing.assert_allclose(result[f.BOTH], result[f.ALIGN] + result[f.PHASE])
        np.testing.assert_allclose(result[f.PHASE], -result[f.OPPOSITE])
        np.testing.assert_allclose(x @ result[f.PHASE], goal[:, :1], atol=0.1)

    def test_files(self):
        direct = list(z.jobs(z.DIRECT))
        self.assertEqual(len(direct), len(f.EDITS))
        self.assertIn(z.prior.marker(z.DIRECT, f.DATE), direct[0].requires)
        self.assertNotIn(z.prior.previous.previous.JOINT, f.ORDER)
        self.assertEqual(f.path(f.DATE), f.date.path(f.DATE))
        self.assertEqual(f.path(f.BASE), f.path(f.RESET))
        for panel in z.PANELS:
            jobs = list(z.jobs(panel))
            self.assertEqual(jobs[-1].marker, z.marker(panel, f.RESET))
            self.assertTrue(
                all(
                    j.command[-3:] == (z.SCRIPT.name, panel, j.command[-1])
                    for j in jobs
                )
            )
            for a, b in pairwise(jobs):
                self.assertIn(a.marker, b.requires)
            self.assertIn(f.READY, jobs[0].requires)
