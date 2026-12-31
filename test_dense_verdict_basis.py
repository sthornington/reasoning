"""Check the constrained output projection independently of the GPU."""

import unittest
from importlib.util import find_spec

import dense_verdict_basis as v


@unittest.skipUnless(find_spec("numpy"), "Study image supplies NumPy")
class Readout(unittest.TestCase):
    def test_projection(self):
        import numpy as np

        rng = np.random.default_rng(2741)
        first, second = rng.normal(size=(4, 23)), rng.normal(size=(17, 4))
        head = rng.normal(size=17)
        X = rng.normal(size=(156, 23))
        w = {k: rng.normal(size=23) for k in v.f.FIXED}
        basis = v.split(first, second, head, X)
        h, side, energy = basis
        np.testing.assert_allclose(h @ side, 0, atol=1e-10)
        np.testing.assert_allclose(side.T @ side, np.eye(4), atol=1e-10)
        M = 2 * second @ first
        perp = np.eye(17) - np.outer(h, h)
        total = np.linalg.norm(X @ M.T @ perp) ** 2
        for arm in v.WRITES:
            a, z, lost, err = v.aligned(first, second, head, basis, w, arm)
            self.assertEqual(a.shape, first.shape)
            self.assertEqual(z.shape, second.shape)
            expected = w[v.LONG] if arm == v.WRONG else w.get(arm, 0)
            delta = 2 * z.astype(float) @ a.astype(float) - M
            np.testing.assert_allclose(head @ delta - expected, err, atol=1e-10)
            self.assertLess(np.linalg.norm(err), 0.005 * np.linalg.norm(head @ M))
            self.assertAlmostEqual(lost, energy[0 if arm == v.WRONG else 3])
            self.assertAlmostEqual(
                np.linalg.norm(X @ delta.T @ perp) ** 2 / total, lost, delta=0.001
            )
        self.assertGreater(energy[0], energy[-1])
        with self.assertRaises(ValueError):
            v.split(first, np.zeros_like(second), head, X)
        with self.assertRaises(ValueError):
            v.aligned(first, second, head, basis, w, v.RESET)


class Deployment(unittest.TestCase):
    def test_order_and_rollback(self):
        import dense_basis_trial as trial
        import dense_verdict_broad as unrelated
        from dense_deliberation_report import controls

        jobs = list(v.jobs())
        for panel in trial.t.PANELS:
            jobs.extend(trial.jobs(panel))
        jobs.extend(unrelated.jobs())
        self.assertEqual(len(jobs), 38)
        remaining = {w.marker for w in jobs}
        keys = {w.key for w in jobs}
        self.assertEqual(len(remaining), len(jobs))
        self.assertEqual(len(keys), len(jobs))
        for job in jobs:
            self.assertTrue(remaining.isdisjoint(job.requires))
            remaining.remove(job.marker)
            if job.key.endswith("-restore"):
                self.assertGreaterEqual(len(job.requires), 6)
        with self.assertRaises(ValueError):
            unrelated.marker(v.d.UNION, v.SHORT)
        self.assertEqual(
            list(controls("sorted long", {"free", "sorted remove"})),
            ["base", "free", "sorted remove"],
        )
