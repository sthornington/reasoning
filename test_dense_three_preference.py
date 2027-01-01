"""Cross-check the four-row dual fit, reference split and conservative teacher counts."""

from unittest import TestCase

import numpy as np

import dense_three_name_report as name
import dense_three_preference_report as r

z = r.trial
f = z.fit


class Preferences(TestCase):
    def test_dual(self):
        rng = np.random.default_rng(837)
        x = rng.normal(size=(30, 5))
        a = rng.normal(size=(30, 4))
        y = rng.normal(size=(30, 3))
        weights = rng.choice([1.0, 5.0], size=30)
        out = f.solve(x, a, y, weights)
        features = (x[:, :, None] * a[:, None, :]).reshape(30, -1)
        ridge = f.RIDGE * np.sum(features**2) / 30
        direct = np.linalg.solve(
            (features.T * weights) @ features + ridge * np.eye(20),
            (features.T * weights) @ y,
        )
        np.testing.assert_allclose(
            direct, np.column_stack([v.ravel() for v in out]), rtol=1e-9, atol=1e-9
        )
        with self.assertRaises(ValueError):
            f.solve(x, a, y, weights * 0)

    def test_exact_change(self):
        rng = np.random.default_rng(914)
        x = rng.normal(size=(32, 25))
        g = rng.normal(size=(32, 4))
        u = rng.normal(size=(32, 4))
        update = rng.normal(size=(25, 4))
        np.testing.assert_allclose(
            (f.features(g) * (x @ update)).sum(axis=1),
            f.parent.mux.signal(g, u + x @ update) - f.parent.mux.signal(g, u),
            atol=1e-10,
        )
        guard = rng.normal(size=(9, 25))
        b = f.basis(guard, x)
        np.testing.assert_allclose(guard @ b, 0, atol=1e-10)
        self.assertEqual(b.shape, (25, 12))
        np.testing.assert_allclose(b.T @ b, np.eye(12), atol=1e-10)

    def test_stable_reading(self):
        t = name.teacher
        qs = t.questions()
        scores = {arm: [1 if q.answer == "YES" else -1 for q in qs] for arm in t.ARMS}
        scores[t.RESET][0] *= -1
        scores[t.RESET][1] = 0
        scores[t.BIAS][2] *= -1
        scores[t.BIAS][0] *= -1
        records = name.stability(qs, scores)
        bias = [v for v in records if v[2] == t.BIAS]
        self.assertEqual(sum(v[4] for v in bias), 766)
        self.assertEqual(sum(v[8] for v in bias), 1)
        self.assertEqual(sum(v[7] for v in bias), 0)

    def test_disjoint_jobs(self):
        jobs = [
            f.job(),
            z.fresh.job(),
            z.fresh.reference_job(),
            *(j for p in z.PANELS for j in z.jobs(p)),
        ]
        self.assertEqual(len(jobs), len({j.marker for j in jobs}))
        self.assertTrue(set(r.milestones()) <= {j.marker for j in jobs})
        self.assertTrue(all(z.fresh.DEST not in j.requires for j in jobs))
        self.assertNotIn(z.fresh.READY, f.job().requires)
        self.assertIn(f.READY, z.fresh.job().requires)
        self.assertEqual(z.fresh.reference().DEST, z.fresh.DEST)
        self.assertEqual(z.stage(z.NEW).cases.READY, z.fresh.READY)
        earlier = {q.prompt for q in z.prior.fresh.questions()}
        self.assertTrue(
            earlier.isdisjoint(q.prompt for q in z.fresh.panel().questions())
        )
        self.assertEqual(
            z.stage(z.NEW).gain.head(f.REMOVE), z.stage(z.NEW).gain.head(f.BOOST)
        )
