import unittest
from types import SimpleNamespace

import numpy as np

import dense_three_premature_report as swap
import dense_three_relearn_report as report

f = report.fit
r = f.repair
t = report.trial


class Comparison(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(6002)
        self.x, self.guard = (gen.normal(size=(n, 12)) for n in (32, 4))
        self.h, self.goal = (gen.normal(size=(32, 8)) for _ in range(2))
        label = gen.normal(size=(32, 2))
        self.labels = np.column_stack([label, label[:, 1] * (-1) ** np.arange(32)])

    def test_derivative(self):
        _, jac = r.signal_and_jacobian(self.h)
        for j, v in enumerate(np.eye(8) * 1e-5):
            plus, minus = [
                r.signal_and_jacobian(x)[0] for x in (self.h + v, self.h - v)
            ]
            np.testing.assert_allclose((plus - minus) / 2e-5, jac[:, j], atol=1e-9)

    def test_refinement(self):
        updates = r.fit(self.x, self.h, self.goal, self.labels, self.guard)
        self.assertEqual(set(updates), set(r.METHODS))
        for m in updates.values():
            np.testing.assert_allclose(self.guard @ m, 0, atol=1e-11)

        def loss(a):
            return r.metrics(self.h + self.x @ updates[a], self.goal)[1]

        self.assertLess(loss(r.SIGNAL), loss(r.STATE))
        with self.assertRaises(ValueError):
            r.project(self.x, np.eye(12))
        with self.assertRaises(ValueError):
            r.project(self.x, self.guard * 0)

    def test_value_only(self):
        goals = r.goals(self.h, self.labels)
        for a in (r.CAUSE, r.CONTROL, r.OUTPUT):
            np.testing.assert_array_equal(goals[a][:, :4], self.h[:, :4])
            np.testing.assert_allclose(
                np.diff(goals[a][:, 4:]), np.diff(self.h[:, 4:]), atol=1e-10
            )
        np.testing.assert_allclose(
            goals[r.CONTROL][:, 4:].mean(1),
            goals[r.CAUSE][:, 4:].mean(1) * (-1) ** np.arange(32),
        )

    def test_folds(self):
        qs = [
            SimpleNamespace(kind=a, group=f"{a}-{n}")
            for a in f.sketch.tasks.KINDS
            for n in range(8)
            for _ in range(36)
        ]
        fold = f.sketch.tasks.groups(qs)[2]
        self.assertTrue(all(len(set(v)) == 1 for v in fold.reshape(32, 36)))
        self.assertEqual(np.bincount(fold).tolist(), [288] * 4)
        w = np.zeros((12, 8))
        held, updates = r.study(
            self.x, self.h, w, self.goal, self.labels, self.guard, np.arange(32) % 4
        )
        self.assertEqual(held[r.RAW], r.metrics(self.h, self.goal))
        self.assertEqual(set(held), {r.RAW, *updates})
        with self.assertRaises(ValueError):
            r.study(
                self.x, self.h, w, self.goal, self.labels, self.guard, np.arange(32) % 3
            )

    def test_schedule(self):
        seen = set()
        for cut in f.CUTS:
            for p in t.PANELS:
                jobs = list(t.jobs(p, cut))
                self.assertEqual(
                    [j.marker for j in jobs], [t.marker(p, cut, a) for a in t.ORDER]
                )
                for i, j in enumerate(jobs):
                    self.assertNotIn(j.marker, seen)
                    seen.add(j.marker)
                    if i:
                        self.assertIn(jobs[i - 1].marker, j.requires)
                    if p != t.CROSS:
                        self.assertIn(t.marker(t.CROSS, cut, t.RESET), j.requires)
        self.assertEqual(len(seen), 72)

    def test_paired_damage(self):
        self.assertEqual(
            report.trace(
                {"a": 0, "b": 1, "c": 2, "d": 3},
                {"a", "b", "c"},
                {"a", "b", "d"},
                [1, -1, 1, -1],
                [-1, 1, 1, 1],
                [1, 1, 1, -1],
            ),
            (3, 2, 1, 1, 1, 1, 0),
        )
        cases = {("reason", i) for i in range(8)}
        self.assertEqual(report.interval(set(), cases), (8, 8, 8))
        self.assertEqual(report.interval(cases, set()), (-8, -8, -8))
        self.assertEqual(report.interval(set(), {("reason", 1)}), (1, 0, 3))
        self.assertEqual(
            report.changes({1, 2, 3, 4}, {1, 3, 5}, {2, 5}, {1, 4, 6}),
            (4, 2, 2, 2, 1, 2, 1, 1),
        )
        qs = [
            SimpleNamespace(group="case", code=c, direction=d, side=s)
            for c in ("ab", "ba")
            for d in (0, 1)
            for s in (0, 1)
        ]
        pairs, sets = swap.linked(qs, {0, 1, 2, 3, 4, 7})
        self.assertEqual(len(pairs), 2)
        self.assertEqual(sets, {("case", "ab")})
