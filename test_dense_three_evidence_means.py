import unittest

import numpy as np

import dense_three_evidence_means_report as report

m = report.m


class OffsetTests(unittest.TestCase):
    def test_projection_and_controls(self):
        rng = np.random.default_rng(4217)
        x = rng.normal(size=(80, 24))
        mean = m.groups(x).mean(axis=1)
        dx = x - np.repeat(mean, 8, axis=0)
        r = m.remove(dx, mean)
        np.testing.assert_allclose(r @ (mean - mean.mean(axis=0)).T, 0, atol=1e-10)
        np.testing.assert_allclose(m.remove(r, mean), r, atol=1e-10)
        with self.assertRaises(ValueError):
            m.remove(dx, np.zeros_like(mean))
        shuffle = m.groups(x, True)
        np.testing.assert_array_equal(
            np.sort(shuffle, axis=0), np.sort(m.groups(x), axis=0)
        )
        np.testing.assert_array_equal(shuffle, m.groups(x, True))
        self.assertFalse(np.allclose(mean, shuffle.mean(axis=1)))
        y = m.a.signs(len(x))[:, :2]
        trained = m.learn(x, y)
        self.assertEqual(set(trained), set(m.EDITS))
        for v in (m.PROJECT, m.TEACHER):
            w = trained[v]
            np.testing.assert_allclose(mean @ w[:-1] + w[-1], 0, atol=1e-6)
        w = trained[m.SHAM]
        np.testing.assert_allclose(shuffle.mean(1) @ w[:-1] + w[-1], 0, atol=1e-6)
        with self.assertRaises(ValueError):
            m.learn(x, y + 1)

    def test_offsets_only_diagnostic(self):
        scores = m.a.signs(32)[:, 0] * 0.5 + 3.25
        self.assertEqual(m.diagnostics(scores, 0), [16, 16, 0, 32, 3.25, 0.5, 0.0])
        with self.assertRaises(ValueError):
            m.groups(np.zeros((15, 2)))

    def test_separate_installed_weights(self):
        self.assertFalse(set(report.milestones()) & set(report.old.milestones()))
        self.assertEqual(m.trial.fit.ORDER, m.ORDER)
        self.assertEqual(m.study.sessions.engine.ORDER, m.ORDER)
        self.assertEqual(m.old.model.ORDER, m.old.ORDER)
        self.assertIsNot(m.old.model, m.model)
        for c in m.a.CUTS:
            jobs = list(m.jobs(c))
            self.assertEqual(len(jobs), 16)
            self.assertEqual(m.head(c, m.RESET), m.old.head(c, m.BASE))
            self.assertEqual(jobs[6].marker, m.trial.marker(c))
            self.assertEqual(jobs[12].marker, m.sessions.engine.marker(c))
            self.assertIn(m.old.trial.marker(c), jobs[1].requires)
            self.assertIn(m.old.sessions.engine.marker(c), jobs[7].requires)
            self.assertTrue(all(j.marker.is_relative_to(m.ROOT) for j in jobs))
            self.assertTrue(all(m.SCRIPT.name in j.command for j in jobs[1:]))
            self.assertTrue(all(j.key.startswith("evidence-means-") for j in jobs))
