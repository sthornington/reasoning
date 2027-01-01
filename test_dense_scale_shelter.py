import unittest

import numpy as np

import dense_scale_shelter_report as report
from dense_scale_shelter_report import fit, t, trial


class EvidenceProtection(unittest.TestCase):
    def test_constrained_fit(self):
        rng = np.random.default_rng(43891)
        x = rng.normal(size=(32, 11))
        gram = x.T @ x
        u = np.eye(11)[:, :3]
        left = rng.normal(size=(11, 4))
        right = rng.normal(size=(4, 13))
        right[1] += right[2]
        fitted, (lam, error, response, objective) = fit.solve(gram, u, left, right)
        ref = np.linalg.solve(gram[3:, 3:] + lam * np.eye(8), -(gram @ left)[3:])
        np.testing.assert_allclose(fitted[3:] - left[3:], ref, atol=1e-12)
        np.testing.assert_allclose(fitted[:3], left[:3], atol=1e-12)
        self.assertLess(error, 1e-9)
        self.assertLess(response, objective)
        self.assertLess(objective, 1)
        right[0] = right[1]
        with self.assertRaises(ValueError):
            fit.solve(gram, u, left, right)

    def test_fit_screen(self):
        doc = {
            "response": {"held": {fit.SAFE: 0.3, fit.QUESTION: 0.5}},
            "train": {fit.SAFE: [1, 1e-7]},
        }
        self.assertTrue(fit.gate(doc))
        doc["train"][fit.SAFE][1] = 0.001
        self.assertFalse(fit.gate(doc))
        doc["train"][fit.SAFE][1] = 0
        doc["response"]["held"][fit.QUESTION] = 0.2
        self.assertFalse(fit.gate(doc))
        doc["response"]["held"] = {fit.SAFE: 0.51, fit.QUESTION: 0.8}
        self.assertFalse(fit.gate(doc))

    def test_every_metric_required(self):
        hits = {m: [set(range(3)) for _ in range(5)] for m in fit.FILES}
        self.assertTrue(report.preserved(hits))
        for i in range(5):
            hits[fit.SAFE][i].remove(2)
            self.assertEqual(report.preserved(hits), i == 4)
            hits[fit.SAFE][i].add(2)
        counts = {m: (30, 18) for m in t.ARMS}
        for x, y, expected in ((30, 19, False), (31, 17, False), (31, 18, True)):
            counts[fit.SAFE] = (x, y)
            self.assertEqual(report.recovered(counts), expected)
        counts[fit.REVERSE] = (31, 15)
        self.assertFalse(report.recovered(counts))

    def test_isolated_order(self):
        jobs = [*trial.jobs(), *t.jobs()]
        self.assertIs(trial.base.original.__globals__, trial.writer.__dict__)
        self.assertIsNot(trial.writer, trial.parent.writer)
        self.assertEqual(len(jobs), 8 + len(t.PANELS) * (len(t.ARMS) + 1))
        self.assertEqual(len({job.key for job in jobs}), len(jobs))
        prior = set()
        for job in jobs:
            self.assertNotIn(job.marker, prior)
            self.assertIn(fit.READY, job.requires)
            self.assertTrue(job.marker.is_relative_to(fit.ROOT))
            self.assertTrue(
                all(
                    m in prior or m == fit.READY
                    for m in job.requires
                    if m.is_relative_to(fit.ROOT)
                )
            )
            prior.add(job.marker)
        self.assertEqual(
            set(report.milestones()) - {fit.READY}, set(report.milestones()) & prior
        )
        self.assertEqual(jobs[7].marker, trial.writer.marker(trial.w.WRITE, fit.RELOAD))
        self.assertTrue(all(jobs[7].marker in a.requires for a in jobs[8:]))
