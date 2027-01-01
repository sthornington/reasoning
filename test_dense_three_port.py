import unittest

import numpy as np

import dense_three_port_report as r

fit, trial = r.fit, r.trial
m = fit.factors


class CrossCut(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6369)
        self.n = 144
        self.x = self.rng.normal(size=(self.n, 12))
        self.guard = np.zeros((1, 12))
        self.guard[0, 0] = 1
        self.h = self.rng.normal(size=(self.n, 8))
        self.fold = np.arange(self.n) % 4
        self.strata = [(i % 3,) for i in range(self.n)]
        self.v = self.rng.normal(size=12)
        self.v[0] = 0

    def test_latent_effect(self):
        delta = self.rng.normal(size=self.n)
        orig = self.h.copy()
        orig[:, 4:] += delta[:, None]
        signed = m.steps.solver.signal_and_jacobian
        np.testing.assert_allclose(
            signed(orig)[0] - signed(self.h)[0],
            m.response(self.h) * delta,
            atol=1.0e-10,
        )

    def test_control(self):
        index = m.shuffle(self.strata)
        self.assertEqual(sorted(index), list(range(self.n)))
        for i, j in enumerate(index):
            self.assertNotEqual(i, j)
            self.assertEqual(self.strata[i], self.strata[j])
        with self.assertRaises(ValueError):
            m.shuffle([("a",), ("b",)])

    def test_transport(self):
        # An orthogonal coordinate change outside the protected space.
        source = self.x.copy()
        source[:, 1:] = self.x[:, 1:][:, ::-1]
        weights, metrics = m.study(
            (source, self.h),
            (self.x, self.h, self.guard),
            self.v,
            self.fold,
            self.strata,
        )
        self.assertGreater(metrics[m.COPY][0], 0.2)
        self.assertLess(metrics[m.ANCHOR][0], 0.01)
        self.assertGreater(metrics[m.WRONG][0], metrics[m.ANCHOR][0])
        self.assertAlmostEqual(
            np.linalg.norm(weights[m.WRONG]), np.linalg.norm(weights[m.ANCHOR])
        )
        for a, v in weights.items():
            np.testing.assert_allclose(self.guard @ v, 0, atol=1.0e-9)
            self.assertEqual(len(metrics[a]), 5)

    def test_identity(self):
        w, stats = m.study(
            (self.x, self.h),
            (self.x, self.h, self.guard),
            self.v,
            self.fold,
            self.strata,
        )
        for a in (m.ANCHOR, m.VALUE, m.COPY):
            np.testing.assert_allclose(w[a], self.v, atol=1.0e-8)
            self.assertLess(stats[a][0], 1.0e-8)

    def test_no_overlap(self):
        plan = [
            *r.experiment.calibration(),
            *(j for p in trial.PANELS for j in r.experiment.jobs(p)),
        ]
        self.assertEqual(len(plan), 93)
        self.assertTrue(all(j.key.startswith("port-") for j in plan))
        self.assertEqual(len({j.marker for j in plan}), len(plan))
        for c in fit.CUTS:
            self.assertNotEqual(c, fit.DONORS[c])
            self.assertEqual(fit.head(c, m.BASE), fit.prior.head(c, fit.START))
            self.assertEqual(fit.head(c, m.BASE), fit.head(c, m.RESET))
            self.assertEqual(trial.engine(c).fit.head(m.VALUE), fit.head(c, m.VALUE))
        self.assertNotIn(fit.HISTORY, fit.src.CUTS)

    def test_table(self):
        z = r.transferred()
        out = {u: {("parcel", 0)} for u in z.fit.UNITS}
        models = {a: out for a in fit.ORDER[:-1]}
        ref = {"direct": {z.paired.prior.JOINT: out}}
        self.assertTrue(z.compare(z.paired.prior.JOINT, models, ref))
        self.assertTrue(z.families(models, ref))


if __name__ == "__main__":
    unittest.main()
