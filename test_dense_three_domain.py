import unittest

import numpy as np

import dense_three_domain_report as report

s, d = report.fit, report.data


class DomainTest(unittest.TestCase):
    def test_first_differing_token(self):
        expected = (19267, 4061, 27, 33, 2)
        for i in range(5):
            old = (*expected[:i], 14, *expected[i + 1 :])
            self.assertEqual(report.first_difference(old, expected), i)
        self.assertEqual(report.first_difference(expected, expected[:-1]), 5)

    def test_independent_bits(self):
        grid = [[12, i // 4, (i // 2) % 2, i % 2] for i in range(8)]
        d.factorial(grid)
        for bad in (
            grid[:-1],
            grid[:7] + [grid[6]],
            grid[:7] + [[8, 1, 1, 1]],
            grid[:7] + [[12, 1]],
        ):
            with self.assertRaises(ValueError):
                d.factorial(bad)

    def test_groups_and_changes(self):
        roles = [0] * 4 + [1, 1, 2, 2]
        self.assertEqual(s.paired([True] * 8, roles), [8, 6, 6, 1])
        self.assertEqual(s.paired([True] * 4 + [False] * 4, roles), [4, 0, 4, 0])
        with self.assertRaises(ValueError):
            s.paired([True] * 8, roles[::-1])
        with self.assertRaises(ValueError):
            s.pairs(3)
        scores = np.eye(3)[roles].tolist()
        for _, _, n, move, large, both, cond in report.movement(scores):
            self.assertEqual([n, move, large, both], [2] * 4)
        self.assertEqual(cond, 2)
        for v in scores:
            v[0] += 4
        for _, _, n, move, large, both, cond in report.movement(scores):
            self.assertEqual([n, move, large, both], [2, 2, 2, 0])
        scores[1][0] += 8
        self.assertLess(next(report.movement(scores))[5], 2)

    def test_true_shift_vs_shuffle(self):
        x = np.repeat(np.arange(d.TOPICS), d.SUBJECTS * d.STATES)[:, None].astype(float)
        prior = s.means(x, False)
        control = s.means(x, True)
        self.assertTrue(np.linalg.norm(prior) > 5 * np.linalg.norm(control))
        np.testing.assert_array_equal(control, s.means(x, True))
        self.assertAlmostEqual(float(prior.sum()), 0)
        self.assertAlmostEqual(float(control.sum()), 0)

    def test_independent_solve(self):
        rng = np.random.default_rng(12)
        design = rng.normal(size=(45, 21))
        roles = rng.integers(-1, 6, len(design))
        calib = rng.normal(size=(d.TRAIN, 21))
        fits = s.learn(design, roles, calib)
        gram = design.T @ design + s.RIDGE * np.eye(21)
        target = (roles[:, None] == np.arange(3)).astype(float)
        target -= target.mean(axis=1)[:, None]
        rhs = design.T @ target
        np.testing.assert_allclose(fits[s.PLAIN], np.linalg.solve(gram, rhs), atol=1e-9)
        for a in (s.PROJECT, s.MIX):
            m = s.means(calib, a == s.MIX)[:-1]
            constrained = np.block([[gram, m.T], [m, np.zeros((15, 15))]])
            expected = np.linalg.solve(
                constrained, np.vstack((rhs, np.zeros((15, 3))))
            )[:21]
            np.testing.assert_allclose(fits[a], expected, atol=1e-8)
            np.testing.assert_allclose(m @ fits[a], 0, atol=1e-10)
            np.testing.assert_allclose(fits[a].sum(axis=1), 0, atol=1e-9)

    def test_termination(self):
        qs = [{"gold": "FACT P"}, {"gold": "YES 275 8.1"}, {"gold": "WEB 2020-11"}]
        self.assertEqual(
            report.outcomes(
                qs, [("FACT P", False), ("NO 275 8.1", True), ("WEB 2020-11", True)]
            ),
            ({0, 1, 2}, {2}),
        )
        self.assertEqual(
            report.outcomes(qs, [("FACTS", True), ("", True), ("Web 2020-11", True)]),
            (set(), set()),
        )

    def test_campaign(self):
        jobs = [d.job(), d.teacher_job()]
        for c in s.f.cap.CUTS:
            jobs.extend(
                (s.capture.job(c), s.fit_job(c), *report.trial.jobs(c), *s.jobs(c))
            )
            self.assertEqual(s.head(c, s.BASE), s.head(c, s.RESET))
            self.assertEqual(s.head(c, s.BASE), s.s.head(c, s.s.BOTH))
            self.assertIn(s.sessions.engine.marker(c), [j.marker for j in jobs])
        self.assertEqual(len(jobs), 32)
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
