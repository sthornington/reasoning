"""Selector controls must agree on the gates, and never need an answer key."""

from itertools import pairwise, product
from unittest import TestCase

import numpy as np

import dense_three_mux_trial as study

fit = study.fit
m = fit.mux
qs = [fit.data.questions()[i] for i in fit.data.indices(fit.KIND)]


class SelectorTests(TestCase):
    def test_targets_and_signs(self):
        cond = np.array(list(product([-1, 1], repeat=2)), dtype=float)
        values = np.array([[-1, 1]] * 4)
        g, u = m.targets(values, cond)
        self.assertTrue(np.allclose(u[m.ROUTE], u[m.SWAP][:, [1, 0, 3, 2]]))
        self.assertTrue(np.all(u[m.POOL] == 0))
        self.assertTrue(np.all(np.sign(m.signal(g, u[m.ROUTE])) == cond.prod(1)))
        self.assertTrue(np.all(np.sign(m.signal(g, u[m.SWAP])) == -cond.prod(1)))
        self.assertTrue(np.all(np.sign(m.signal(g, u[m.DIRECT])) == cond.prod(1)))
        np.testing.assert_allclose(m.signal(g, u[m.WIDE]), 4 * m.signal(g, u[m.ROUTE]))
        np.testing.assert_allclose(u[m.WIDE] + u[m.OTHER], 2 * u[m.POOL])
        for v in (-1, 1):
            gate, up = m.targets(values * 0 + v, cond)
            self.assertTrue(all(np.allclose(a, v) for a in up.values()))
            np.testing.assert_allclose(gate, g)

    def test_anchors_without_answers(self):
        signals = np.array(
            [
                q.left + q.right + 3 * q.limit + q.world if q.left == q.right else 1e6
                for q in qs
            ]
        )
        blind = [q._replace(answer="", prompt="") for q in qs]
        anchors = m.anchors(blind, signals)
        for i, q in enumerate(qs):
            self.assertEqual(
                anchors[i].tolist(),
                [2 * s + 3 * q.limit - 4 for s in (q.left, q.right)],
            )
        np.testing.assert_allclose(m.anchors(qs, signals), anchors)
        np.testing.assert_allclose(m.labels(qs), m.labels(blind))
        with self.assertRaises(ValueError):
            m.anchors([q for q in qs if q.right], [0.0] * sum(q.right for q in qs))
        with self.assertRaises(ValueError):
            m.targets(anchors, np.zeros_like(anchors))

    def test_guard_and_solve(self):
        rng = np.random.default_rng(883)
        x = rng.normal(size=(36, 21))
        guard = np.repeat(rng.normal(size=(8, 21)), 2, axis=0)
        clean, rank = m.residual(x, guard)
        self.assertEqual(rank, 8)
        changes = m.solve(clean, rng.normal(size=(36, 5)))
        np.testing.assert_allclose(guard @ changes, 0, atol=1e-9)
        with self.assertRaises(ValueError):
            m.residual(x, np.zeros_like(guard))
        with self.assertRaises(ValueError):
            m.solve(np.zeros_like(x), x)

    def test_two_locations(self):
        n = 8 * fit.w.W
        src = bytes(2 * n + 21)
        parts = [bytes([1]) * n, bytes([2]) * n]
        changed = fit.replace(src, [5, n + 10], parts)
        self.assertEqual(changed, bytes(5) + parts[0] + bytes(5) + parts[1] + bytes(11))
        for pos in ([5, 10], [-1, n], [5, n + 22]):
            with self.assertRaises(ValueError):
                fit.replace(src, pos, parts)

    def test_jobs_and_unpatched_requests(self):
        self.assertEqual(fit.job().marker, fit.READY)
        for key in study.PANELS:
            jobs = list(study.jobs(key))
            self.assertEqual(len(jobs), len(fit.ORDER))
            self.assertEqual(jobs[-1].marker, study.stage().marker(key, fit.RESET))
            self.assertIn(fit.READY, jobs[0].requires)
            for prev, nxt in pairwise(jobs):
                self.assertIn(prev.marker, nxt.requires)
        self.assertEqual(study.stage().gain.adapter(m.WIDE), m.WIDE)
        self.assertTrue(
            all(
                study.stage().gain.head(a) == study.control.prior.HEAD
                for a in fit.ORDER
            )
        )
