import unittest
from itertools import product

import dense_compare_trial as t

c, f = t.c, t.fit


class TestCompare(unittest.TestCase):
    def test_comparison_lead(self):
        import numpy as np

        import dense_compare_lead as lead

        n = lead.N
        delta = lead.offset([[3.0, 0, 2, 1]] * n, [[-1.0, 1.0, 1.0, 0]] * n)
        self.assertEqual(delta, 2.0)
        with self.assertRaises(ValueError):
            lead.offset([[3, 1, 2, 4]], [[0, 0, 0, 0]])
        y = np.linspace(-1, 1, n)
        target = np.cos(y)
        b = lead.design(y, target, delta, t.s.GUARDS)
        np.testing.assert_allclose(y + b[:n, 0] - b[:n, 1], target)
        np.testing.assert_allclose(b[:n, :2].mean(1), 2.0)
        self.assertFalse(b[n:].any() or b[:, 2:].any())
        trial = lead.experiment().stage(lead.CUT)
        self.assertEqual(trial.c.MODES, lead.MODES)
        self.assertNotEqual(trial.c.MODES, lead.q.stage(lead.CUT).c.MODES)
        self.assertFalse(
            {x.marker for x in lead.jobs()} & {x.marker for x in lead.q.jobs()}
        )
        self.assertEqual(len(list(lead.jobs())), 19)

    def test_extras(self):
        from dense_compare_lead_report import requests

        facts = ("facts", "x")
        web = ("web", "y")
        earlier = [(*web, 1), (*web, 1), ("web", "z", 1)]
        answer = ("answer", "", 1)
        self.assertEqual(requests([facts, web], [*earlier, answer]), (1, 2))
        self.assertEqual(
            requests([facts, web], [*earlier, (*facts, 1), answer]), (0, 2)
        )

    def test_independent_manifests(self):
        import dense_compare_cuts as q

        jobs = list(q.jobs())
        self.assertEqual(len(jobs), 57)
        self.assertEqual(len({x.key for x in jobs}), len(jobs))
        owners = {x.marker: x for x in jobs}
        self.assertEqual(len(owners), len(jobs))
        for k in q.CUTS:
            trial = q.stage(k)
            stage = trial.c
            self.assertEqual(stage.W, q.j.WIDE)
            self.assertEqual(trial.fit.g.WIDTH, 3072)
            self.assertEqual(trial.fit.checked.__defaults__[0], stage.READY)
            self.assertIn(stage.marker(q.BASE), owners[stage.READY].requires)
            self.assertIn(
                stage.marker(stage.RESET), owners[trial.marker(q.BASE)].requires
            )
            self.assertIn(
                trial.marker(stage.RESET),
                owners[trial.marker(q.BASE, trial.TOOLS)].requires,
            )
            self.assertNotEqual(stage.marker(q.BASE), c.marker(c.BASE))
        self.assertEqual(c.W, q.j.NARROW)
        self.assertEqual(f.g.WIDTH, 2816)

    def test_reasoning_dependencies(self):
        import dense_compare_reason as r

        jobs = list(r.jobs())
        self.assertEqual(len(jobs), 4)
        for job in jobs:
            self.assertIn(t.marker(c.RESET, t.TOOLS), job.requires)
            self.assertIn(t.t.prior.stage().marker(c.W, t.t.u.PACK), job.requires)
            self.assertIn(r.d.TEACHER, job.requires)

    def test_orthogonal(self):
        import numpy as np

        ks = list(product([1, 0], [1, 0], [False, True]))[::-1]
        y = np.array(
            [20 * i + 4 * a + 2 * b + 7 * (2 * a - 1) * (2 * b - 1) for i, a, b in ks]
        )
        x = f.interaction(ks, y)
        np.testing.assert_allclose(x, [7 * (2 * a - 1) * (2 * b - 1) for i, a, b in ks])
        np.testing.assert_allclose(f.interaction(ks, x), x)
        np.testing.assert_allclose(f.interaction(ks, y - x), 0)
        with self.assertRaises(ValueError):
            f.interaction(ks[:-1], y[:-1])

    def test_held(self):
        import numpy as np

        ks = [k for k, *_ in t.s.cases()[1]]
        y = np.arange(96.0)
        wide = y**2
        out = f.targets(ks[:96], y, wide)
        self.assertEqual(list(out), list(c.MODES))
        self.assertAlmostEqual(out["center"].mean(), 0)
        np.testing.assert_allclose(out["direct"], wide)
        with self.assertRaises(ValueError):
            f.targets(ks[96:], y, wide)

    def test_active_bound(self):
        import numpy as np

        a = np.eye(3)
        x, res = f.solve(a, np.array([-0.17, 10, -3]))
        np.testing.assert_allclose(x, [-0.17 / 1.01, 0.5, -0.5], atol=1e-7)
        self.assertLess(res, 1e-6)

    def test_ridge(self):
        import numpy as np

        rng = np.random.default_rng(502)
        a = rng.normal(size=(14, 11))
        y = rng.normal(size=14) * 0.003
        x, _ = f.solve(a, y)
        lam = 0.01 * np.square(a).sum() / len(a)
        np.testing.assert_allclose(
            x, np.linalg.solve(a.T @ a + np.eye(11) * lam, a.T @ y), atol=1e-7
        )

    def test_fresh(self):
        rows = t.cases()[1]
        self.assertEqual(len(rows), 192)
        for k in ("name", "month", "card", "observation"):
            self.assertFalse(
                {q[k] for _, q, _, _ in rows} & {q[k] for _, q, _, _ in t.s.cases()[1]}
            )
        for (key, q, cat, p), (h, r, d, u) in zip(rows[:96], rows[96:], strict=True):
            self.assertEqual((key, cat), (h, d))
            self.assertNotEqual(p, u)
            self.assertEqual(t.e.target(q, cat), t.e.target(r, d))
            self.assertEqual(t.e.target(q, cat) == "YES", key[1] == key[2])
        for group in (rows[:96], rows[96:]):
            actions = [
                [
                    "answer",
                    f"{t.e.target(q, d)} {q['card']} {d[q['month']]['magnitude']}",
                    7,
                ]
                for _, q, d, _ in group
            ]
            self.assertEqual(
                t.t.evaluate(group, actions)[0], [0, 96, 96, 96, 96, 48, 48, 24]
            )

    def test_dependencies(self):
        jobs = [*c.jobs(), f.job(), *t.jobs()]
        files = {x.marker: x for x in jobs}
        self.assertEqual(len(files), len(jobs))
        for m in c.MODES:
            self.assertIn(c.marker(m), files[c.marker(c.RESET)].requires)
            self.assertIn(c.marker(c.RESET), files[t.marker(m)].requires)
            self.assertIn(t.marker(c.RESET), files[t.marker(m, t.TOOLS)].requires)
            self.assertIn(
                t.marker(m, t.TOOLS), files[t.marker(c.RESET, t.TOOLS)].requires
            )
        self.assertIn(c.marker(c.BASE), files[c.READY].requires)
