"""Tests of group selection and the response reconstruction controls."""

import tempfile
from pathlib import Path
from unittest import TestCase, mock

import dense_three_group_report as report

repair = report.repair
screen = report.screen


class GroupScreen(TestCase):
    def test_selection(self):
        import numpy as np

        # Members 2 and 3 are individually large but cancel. Group 4 is protected.
        y = np.array([[1, 0], [0, 2], [0, 5], [0, -5], [0, 0]])
        g = np.stack([screen.gram(y)] * 3)
        picked = screen.ranking(g, [4], 2)
        self.assertEqual(picked["individual"], [0, 1])
        self.assertEqual(picked["joint"], [2, 3])
        self.assertEqual(picked["worst"], [2, 3])
        for ids in picked.values():
            direct = np.linalg.norm(y[ids].sum(0)) / np.linalg.norm(y.sum(0))
            np.testing.assert_allclose(screen.damage(g, ids), [direct] * 3)
        with self.assertRaises(ValueError):
            screen.ranking(g, [4], 5)
        with self.assertRaises(ValueError):
            screen.gram(y[2:4])

    def test_worst_case(self):
        import numpy as np

        first = np.diag([0, 0.3, 0.7])
        final = np.diag([0.6, 0.3, 0.1])
        result = screen.ranking(np.stack([first, first, final]), [2], 1)
        self.assertEqual(result["joint"], [0])
        self.assertEqual(result["worst"], [1])

    def test_training_design(self):
        import numpy as np

        x = [np.arange(3 * n).reshape(n, 3) for n in (17, 6, 15)]
        y = [a * 1.2 + i for i, a in enumerate(x)]
        a, b = repair.design(x, y, "paired")
        p, q = repair.design(x, y, "shuffle")
        np.testing.assert_array_equal(a, p)
        self.assertFalse(np.array_equal(b, q))
        for u, v in zip(np.split(b, [17, 23]), np.split(q, [17, 23]), strict=True):
            np.testing.assert_array_equal(np.sort(u, axis=0), np.sort(v, axis=0))
        t, h = repair.design(x, y, "plain")
        np.testing.assert_array_equal(np.vstack([a[:17], a[23:]]), t)
        np.testing.assert_array_equal(np.vstack([b[:17], b[23:]]), h)

    def test_reduced_ridge_matches_primal(self):
        import numpy as np

        rng = np.random.default_rng(5426)
        x = rng.normal(size=(22, 8))
        y = rng.normal(size=x.shape)
        z = x.T @ x
        z += np.eye(8) * repair.RIDGE * np.trace(z) / len(x)
        ridge = np.linalg.solve(z, x.T @ y)
        # At full rank this is ordinary ridge. At reduced rank the optimal
        # right subspace is given by the augmented least-squares predictions.
        left, right = repair.reduced(x, y, 8)
        np.testing.assert_allclose(left @ right, ridge, atol=1e-11)
        _, _, vh = np.linalg.svd(np.linalg.cholesky(z).T @ ridge)
        a, b = repair.reduced(x, y, 3)
        np.testing.assert_allclose(a @ b, ridge @ vh[:3].T @ vh[:3], atol=1e-11)
        with self.assertRaises(ValueError):
            repair.reduced(x * 0, y, 3)
        with self.assertRaises(ValueError):
            repair.reduced(x, y, 11)

    def test_disk_format(self):
        import numpy as np

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(repair, "ROOT", Path(tmp)),
            mock.patch.object(repair, "W", 6),
        ):
            x = np.arange(18).reshape(6, 3) / 19
            y = 2.5 * x.T
            u, v, digest = repair.roundtrip(4, "plain", 2, x, y)
            file = repair.path(4, "plain", 2)
            self.assertEqual(file.stat().st_size, 48)
            self.assertEqual(repair.checksum(file), digest)
            np.testing.assert_array_equal(u, x[:, :2].astype(np.float16))
            np.testing.assert_array_equal(v, y[:2].astype(np.float16))

    def test_order(self):
        self.assertEqual(tuple(report.milestones()), (screen.READY, repair.READY))
        self.assertEqual(repair.job().requires, (screen.job().marker,))
