"""Validate the constrained regression independently of the model."""

import unittest

import dense_value_fit as f


class ValueTransfer(unittest.TestCase):
    def test_reduced_rank(self):
        import numpy as np

        rng = np.random.default_rng(2971)
        for n, d in ((11, 16), (18, 12)):
            x = rng.normal(size=(n, d))
            x[:, 1] = x[:, 0]
            y = rng.normal(size=(n, d))
            rank = 4
            a, b = f.regression(x, y, rank)
            lam = 0.1 * np.sum(x * x) / n
            chol = np.linalg.cholesky(x.T @ x + lam * np.eye(d))
            res = np.linalg.solve(chol, x.T @ y)
            u, s, v = np.linalg.svd(res, full_matrices=False)
            correct = np.linalg.solve(chol.T, (u[:, :rank] * s[:rank]) @ v[:rank])
            np.testing.assert_allclose(a @ b, correct, atol=1e-11)
            self.assertEqual(np.linalg.matrix_rank(a @ b), rank)
            self.assertRaises(ValueError, f.regression, x * 0, y, rank)

    def test_composition(self):
        import numpy as np

        rng = np.random.default_rng(4962)
        w = rng.normal(size=(21, 32))
        h = rng.normal(size=(9, 32))
        x = h @ w.T
        a, b = f.regression(x, rng.normal(size=x.shape), 5)
        u, v = f.factors(a, b, w, 1)
        r, z = f.factors(a, b, w, -1)
        self.assertTrue(np.array_equal(u, r))
        self.assertTrue(np.array_equal(v, -z))
        y = h @ u.T @ v.T
        self.assertLess(np.linalg.norm(y - x @ a @ b) / np.linalg.norm(y), 0.001)
        self.assertRaises(ValueError, f.factors, a, b, w, 0)
