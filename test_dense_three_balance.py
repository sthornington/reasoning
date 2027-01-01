"""Test paired learning, disjoint folds and rollback requirements."""

from itertools import pairwise
from types import SimpleNamespace
from unittest import TestCase

import dense_three_balance_trial as trial

f = trial.model


class CounterfactualFit(TestCase):
    def test_disjoint_penalty_is_exact_inverse(self):
        import numpy as np

        pairs = np.array([[1, 4], [2, 3]])
        d = np.eye(5)[pairs[:, 1]] - np.eye(5)[pairs[:, 0]]
        for w in (0, 1, 64):
            np.testing.assert_allclose(
                f.penalty(5, pairs, w), np.linalg.inv(np.eye(5) + w * d.T @ d)
            )
        self.assertRaises(ValueError, f.penalty, 5, np.array([[1, 3], [3, 4]]), 1)

    def test_cross_validation_never_sees_held_subject(self):
        import numpy as np

        rng = np.random.default_rng(311)
        z = rng.normal(size=(12, 7))
        k = z @ z.T
        groups = np.arange(12) % 3
        pairs = np.array([[0, 3], [7, 4], [8, 11]])
        y = rng.normal(size=(12, 2))
        _, a = f.solve(k, y, groups, pairs)
        y[groups == 1] *= -10
        _, b = f.solve(k, y, groups, pairs)
        for key in f.EDITS:
            np.testing.assert_array_equal(a[key][groups == 1], b[key][groups == 1])
            self.assertFalse(np.allclose(a[key], b[key]))
        np.testing.assert_array_equal(a[f.REVERSE], -a[f.PAIRED])
        self.assertRaises(ValueError, f.solve, k, y, groups, np.array([[1, 2]]))

    def test_sign_from_teacher_distance_from_problem(self):
        import numpy as np

        q = SimpleNamespace(
            uid="one",
            direction=1,
            code="word",
            prompt="held 22, removed 5. at least 19",
        )
        rows = [[q.uid, "YES", 1, True, "closed"]]
        np.testing.assert_array_equal(f.supervision([q], rows), [[1, 0.5]])
        q.direction = 0
        np.testing.assert_array_equal(f.supervision([q], rows), [[-1, -0.5]])
        rows[0][1] = "NO"
        np.testing.assert_array_equal(f.supervision([q], rows), [[1, 0.5]])

    def test_chain_has_two_independent_rollbacks(self):
        short = list(trial.jobs(trial.SHORT))
        long = list(trial.jobs(trial.LONG))
        self.assertEqual((len(short), len(long)), (8, 7))
        for a, b in pairwise(short + long):
            self.assertIn(a.marker, b.requires)
        for panel, jobs in ((trial.SHORT, short), (trial.LONG, long)):
            self.assertIn(
                trial.previous.marker(panel, f.parent.RESET), jobs[-7].requires
            )
            self.assertEqual(jobs[-1].marker, trial.marker(panel, f.RESET))
