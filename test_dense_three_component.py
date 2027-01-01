"""Exercise cross-task controls, saved-file ordering and exact first-token patches."""

from itertools import pairwise
from unittest import TestCase

import dense_three_component_trial as r
import dense_three_gap_fresh as fresh
import dense_three_mode_cause as c

m = r.fit


class TestComponent(TestCase):
    def test_isolation(self):
        import numpy as np

        rng = np.random.default_rng(1234)
        x = rng.normal(size=(24, 40))
        real = np.repeat(np.arange(4), 6)
        mix = np.tile(np.arange(4), 6)
        u, v = rng.normal(size=(2, 24))
        out, com = m.coefficients(x, u, v, real, mix)
        lam = m.prior.RIDGE * np.sum(x * x) / len(x)
        target = v * np.linalg.norm(u) / np.linalg.norm(v)
        w = x.T @ np.linalg.solve(x @ x.T + lam * np.eye(len(x)), target - u)
        np.testing.assert_allclose(w, out[m.BASE])
        np.testing.assert_allclose(out[m.REMOVE], w - com[:, 0])
        alt, _ = m.coefficients(x, u, np.where(real == 1, -v, v), real, mix)
        diff = x @ (alt[m.ISOLATE] - out[m.ISOLATE])
        np.testing.assert_allclose(diff[real != 1], 0, atol=1e-7)
        self.assertGreater(np.linalg.norm(diff[real == 1]), 0.1)
        self.assertFalse(np.allclose(out[m.ISOLATE], out[m.MIX]))

    def test_groups(self):
        import numpy as np

        qs = fresh.questions()
        real, mix, fold = m.groups(qs)
        for k in range(4):
            for j in range(4):
                self.assertEqual(np.sum((real == k) & (mix == j)), 72)
                self.assertEqual(np.sum((fold == k) & (mix == j)), 72)

    def test_links(self):
        for p in r.PANELS:
            jobs = list(r.jobs(p))
            self.assertIn(m.READY, jobs[0].requires)
            self.assertEqual(
                [j.marker for j in jobs], [r.marker(p, a) for a in m.ORDER]
            )
            for x, y in pairwise(jobs):
                self.assertIn(x.marker, y.requires)
        self.assertEqual(c.ARMS[c.BACK], tuple(reversed(c.ARMS[c.FORWARD])))
        for x, y in pairwise(c.jobs()):
            self.assertIn(x.marker, y.requires)
        req = c.force([[2, 3], [7]], [-1.25, 0.25])
        self.assertEqual(
            c.logic.verify_trace([(2.0, -1.25), (-3.0, 0.25)], [], req), [2.0, -3.0]
        )
        with self.assertRaises(ValueError):
            c.logic.verify_trace([(2.0, 0.0), (-3.0, 0.25)], [], req)
        with self.assertRaises(ValueError):
            c.force([[2]], [float("nan")])

    def test_answer_bias(self):
        import dense_three_budget_report as r

        qs = r.teacher.cases(r.teacher.EXAM)
        gold = [q.answer for q in qs]
        direct = ["NO"] * len(qs)
        lines = r.bias(qs, {r.teacher.SHORT: direct, r.teacher.LONG: gold})
        self.assertIn("| long | 384 | 384 | 768 | 384 | 0 | 384 | 0 | 128 |", lines)
        self.assertIn("| always yes | 768 | 0 | 384 | 0 | 384 | 384 | 0 | 0 |", lines)
        self.assertFalse(r.bias(qs, {r.teacher.SHORT: direct}))

    def test_handoff(self):
        from types import SimpleNamespace

        import dense_three_handoff_report as h

        qs = [SimpleNamespace(kind="order") for _ in range(3)]
        old = ({0, 1}, {0, 1, 2}, {0, 1}, {0, 1})
        new = ({1, 2}, {0, 1, 2}, {1, 2}, {1, 2})
        results = {c.LATE: old, c.RIDGE: new, c.BACK: old, c.FORWARD: new}
        lines = h.paired(qs, {0, 1, 2}, results)
        self.assertIn("| lost | all | 1 | 0 | 1 | 0 | 0 | 0 | 1 | 0 |", lines)
        self.assertIn("| lost | back | 1 | 1 | 1 | 1 | 1 | 0 |", lines)
        self.assertIn("| gained | forward | 1 | 1 | 1 | 1 | 0 | 0 |", lines)
