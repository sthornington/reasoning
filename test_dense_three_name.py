"""Falsify confounds between record preference and conditional selection."""

from unittest import TestCase

import numpy as np

import dense_three_name_report as study

t = study.teacher
n = study.trial


class NameTests(TestCase):
    def test_separating_crossed_effects(self):
        qs = t.questions()
        self.assertEqual(len(qs), 768)

        def terms(q):
            s = 1 - 2 * q.query
            return s * (q.world + 2), s * (q.left - q.right) * 3

        series = [sum(terms(q)) + 5 * q.left + 2 * q.right for q in qs]
        parts = n.decomposition(qs, series)
        for q, y, components in zip(qs, series, parts, strict=True):
            self.assertEqual(components[:2], terms(q))
            self.assertEqual(components[2], (1 - 2 * q.query) * ((q.world + 1) % 8 + 2))
            self.assertEqual(n.patch(n.BOTH, y, components), 5 * q.left + 2 * q.right)
            self.assertEqual(n.patch(n.RESET, y, components), y)
        self.assertEqual(
            sum(a * a for a, _, _ in parts), sum(c * c for _, _, c in parts)
        )
        with self.assertRaises(ValueError):
            n.decomposition(qs[:-1], series[:-1])

    def test_orthogonal_patch_and_matched_norm(self):
        h = np.random.default_rng(4638).normal(size=(t.BATCH, 73))
        b = t.component(h, t.BIAS)
        r = t.component(h, t.ROLE)
        other = t.component(h, t.SHAM)
        np.testing.assert_allclose(t.component(b, t.BIAS), b)
        np.testing.assert_allclose(t.component(r, t.BIAS), 0, atol=1e-11)
        np.testing.assert_allclose(t.component(b, t.ROLE), 0, atol=1e-11)
        np.testing.assert_allclose(t.component(h - r, t.ROLE), 0, atol=1e-11)
        np.testing.assert_allclose(
            np.linalg.norm(r, axis=1), np.linalg.norm(other, axis=1)
        )
        self.assertFalse(np.allclose(r, other))
        for i, (_, a, c) in enumerate(t.CUBE):
            if a == c:
                self.assertFalse(r[i].any())
                self.assertFalse(other[i].any())

    def test_transfer_and_rollback(self):
        q = t.questions()[0]
        source = ([([11, 2], "ok")], [0.0])
        changed = ([([11, 8, 2], "bad")], [0.0])
        for arm in n.ORDER:
            n.verify(arm, source, source, [q])
            with self.assertRaises(ValueError):
                n.verify(arm, changed, source, [q])
        with self.assertRaises(ValueError):
            n.verify(n.ROLE, ([([5, 2], "other")], [0.0]), source, [q])
        jobs = [*n.jobs(), t.job()]
        self.assertEqual(len(jobs), len({j.marker for j in jobs}))
        self.assertTrue(set(study.milestones()) <= {j.marker for j in jobs})
        self.assertNotIn(n.prior.fresh.DEST, t.job().requires)
        self.assertEqual(t.teacher().path(0).parent, t.ROOT)
        self.assertEqual(t.teacher().ARMS, t.ARMS)
