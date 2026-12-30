import unittest

import dense_predict_pool as pool


class JointPrediction(unittest.TestCase):
    def test_kernel_matches_independent_and_concatenated_ridge(self):
        import numpy as np

        rng = np.random.default_rng(7721)
        h = rng.normal(size=(26, 22, 8))
        y = rng.normal(size=(16, 4))
        train = np.arange(12)
        test = np.arange(12, 22)
        grams = h @ h[:, :16].transpose(0, 2, 1)
        values = pool.predict(grams, train, test, y)
        individual = []
        for layer in h:
            individual.append(layer[test] @ pool.m.ridge(layer[train], y[train]))
        np.testing.assert_allclose(
            values["all26 mean"], np.mean(individual, axis=0), atol=1e-9
        )
        scaled = [a / np.linalg.norm(a[train]) for a in h]
        together = np.column_stack(scaled)
        expected = together[test] @ pool.m.ridge(together[train], y[train])
        np.testing.assert_allclose(values["all26 joint"], expected, atol=1e-9)
        # Query-only changes cannot affect the prediction on a different prompt.
        grams[:, 13:] *= 20
        again = pool.predict(grams, train, test, y)
        for key in values:
            np.testing.assert_allclose(values[key][0], again[key][0])
        with self.assertRaises(ValueError):
            pool.predict(grams, train, np.arange(11, 15), y)

    def test_only_joint_improvements_advance(self):
        def records(cv, a, b):
            return {"omitted": [cv] * 4, pool.t.A: [a], pool.t.B: [b]}

        data = {
            "layer20": records(2, 1.4, 0.8),
            "layer23": records(1.5, 0.9, 1.1),
            "mean": records(0.9, 0.8, 0.79),
            "joint": records(0.8, 0.7, 0.8),
        }
        self.assertEqual(pool.passing(data), ["mean"])
        data["mean"]["omitted"] = [1] * 4
        self.assertEqual(pool.passing(data), [])
