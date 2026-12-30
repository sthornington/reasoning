import unittest

import dense_component as m


class Decomposition(unittest.TestCase):
    def test_pure_contrast(self):
        import numpy as np

        basis = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
        v = basis.T.astype("d")
        np.testing.assert_allclose(m.contrasts(v)[:, 0], np.eye(4))
        parts = m.summarize(v[:, 3:4], v[:, 3:4])
        np.testing.assert_allclose(parts, [0, 0, 0, 1, 1, 1])
        with self.assertRaises(ValueError):
            m.contrasts(v[:3])

    def test_control_scaling_and_fit_only(self):
        import numpy as np

        rng = np.random.default_rng(40)
        score = rng.normal(size=32)
        pred = rng.normal(size=(32, 11))
        v = (
            rng.normal(size=(8, 1, 11)) * np.array([1, -1, -1, 1])[None, :, None]
        ).reshape(32, 11)
        z = m.decompose(v, pred, score, 16).astype("d")
        self.assertAlmostEqual(
            np.linalg.norm(z[:16, 0]) / np.linalg.norm(v[:16]), 1.0, places=6
        )
        x = m.t.joint(score[:16, None])
        np.testing.assert_allclose(x.T @ m.t.joint(z[:16, 1]), 0.0, atol=1e-6)
        np.testing.assert_allclose(m.contrasts(z[:, 2])[0], 0.0, atol=1e-6)
        np.testing.assert_allclose(m.contrasts(z[:, 3])[-1], m.t.joint(pred), atol=1e-6)
        np.testing.assert_allclose(3 * z[:, 3], z[:, 4], atol=1e-6)
        np.testing.assert_allclose(z[:, 4], -z[:, 5])
        np.testing.assert_allclose(
            np.linalg.norm(z[:, 4], axis=1), np.linalg.norm(z[:, 6], axis=1)
        )
        v[16:] *= 90
        updated = m.decompose(v, pred, score, 16)
        np.testing.assert_allclose(z[:, 0], updated[:, 0])
