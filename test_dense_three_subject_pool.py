import unittest

import numpy as np

import dense_three_subject_report as report

p = report.pool


class SubjectPoolTests(unittest.TestCase):
    def test_independent_distance_and_local_boundary(self):
        x = np.zeros((2, 32, 4), dtype="<f4")
        for i, j in enumerate([6, 13]):
            x[i, j, 0] = 0.5
            x[i, j + 1, 1] = 0.75
            x[i, j, 2] = 1
            x[i, j + 1, 3] = 0.5
        v = p.features(x)
        np.testing.assert_array_equal(v[:, 20, :28], 0)
        np.testing.assert_array_equal(v[:, 20, 28:], [[0.625, 0.75, 0.5, 0.5]] * 2)
        np.testing.assert_array_equal(v[0, 22, 28:], v[0, 20, 28:])
        np.testing.assert_array_equal(v[0, 24, 28:], 0)
        np.testing.assert_array_equal(v[0, 6, :28], x[0, 3:10].ravel())
        np.testing.assert_array_equal(v[0, 0], 0)
        with self.assertRaises(ValueError):
            p.features(x[:, :, :3])

    def test_predictions_and_support(self):
        rng = np.random.default_rng(420)
        x = rng.normal(0, 0.03, size=(32, 55, 4)).astype("<f4")
        a = np.arange(len(x))
        y = np.stack([rng.integers(8, 20, 32), rng.integers(26, 39, 32)], axis=1)
        x[a, y[:, 0], 2] = 0.7
        x[a, y[:, 0] - 6, 0] = 1
        x[a, y[:, 0] - 5, 1] = 1
        x[a, y[:, 1], 3] = -0.9
        sizes = np.full(len(x), 44)
        weights = p.learn(x, sizes, y)
        self.assertEqual(set(weights), set(p.ORDER))
        self.assertFalse(weights[p.LOCAL][28:].any())
        self.assertFalse(weights[p.POOL][:28].any())
        result = p.predict(x, sizes, weights)
        for k, d in [(p.JOINT, 0), (p.LOCAL, 0), (p.OTHER, 1)]:
            np.testing.assert_array_equal(result[k], y[:, d])
        y[0, 0] = 46
        with self.assertRaises(ValueError):
            p.learn(x, sizes, y)

    def test_pair_report(self):
        rows = {k: [[93, 97, 69, 28, 24, 15, 42, 55]] * 2 for k in p.ORDER}
        self.assertIn(
            "| combined | Reordered | 93 | 97 | 69 | 28 | 24 | 15 | 42 | 55 |",
            report.pooled({"rows": rows}),
        )
        for c in p.f.CUTS:
            self.assertIn(p.s.marker(c), p.job(c).requires)
            self.assertIn(p.marker(c), set(report.milestones()))
