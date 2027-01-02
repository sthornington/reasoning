import unittest
from unittest.mock import patch

import dense_three_action_port_report as r

fit = r.fit
m = r.m


class PortabilityTests(unittest.TestCase):
    def test_independent_forms(self):
        import dense_three_action_repeat as trial

        r = trial.r
        self.assertTrue(r.validate())
        self.assertEqual(len(set(trial.requests())), 1152)
        prior = {
            x for s in (r.p.TRAIN, *r.p.TEST) for x in r.p.all_requests(r.p.panel(s))
        }
        self.assertTrue(prior.isdisjoint(trial.requests()))
        for a, b, c in zip(*(r.panel(s) for s in r.TEST), strict=True):
            self.assertEqual(len({a.user, b.user, c.user}), 3)
            self.assertEqual(a, b._replace(user=a.user))
            self.assertEqual(a, c._replace(user=a.user))

    def test_paths(self):
        import dense_three_action_repeat as trial
        from dense_three_action_port_report import sets as report_sets

        r = trial.r
        for s in r.TEST:
            cases = r.panel(s)
            policy = {(v.system, v.user): (v.move or v.target, 1, True) for v in cases}
            policy.update({r.q.follow(v): (v.target, 1, True) for v in cases if v.move})
            values = trial.cpu().play(s, [policy[k] for k in r.requests(s)])
            self.assertEqual(tuple(map(len, report_sets(values))), (336, 168))
            self.assertEqual(len(values[2]), 96)

    def test_replicated_pairs(self):
        import dense_three_action_repeat_report as rr

        fake = {"a": ({1, 2, 3}, {2, 3}), "b": ({1, 3}, {2, 3}), "c": ({1, 2}, {3})}
        with patch.object(rr.first, "sets", side_effect=lambda x: x):
            self.assertEqual(rr.common(fake, ("a", "b")), ({1, 3}, {2, 3}))
            self.assertEqual(rr.common(fake, ("a", "b", "c")), ({1}, {3}))
            with self.assertRaises(ValueError):
                rr.common(fake, ())

    def test_projection(self):
        import numpy as np

        rng = np.random.default_rng(232)
        x = rng.standard_normal((18, 72))
        y = x + 0.28 * rng.standard_normal((18, 72))
        t = np.eye(5)[rng.integers(5, size=18)]
        w = fit.fit(x, y, t, x - y)
        pool = fit.fit(x, y, t)

        def scores(w, x):
            return x @ w[:, :-1].T + w[:, -1]

        self.assertLess(np.abs(scores(w, x) - scores(w, y)).max(), 1e-5)
        self.assertGreater(np.abs(scores(pool, x) - scores(pool, y)).max(), 1e-5)
        self.assertTrue(np.array_equal(scores(w, x).argmax(axis=1), t.argmax(axis=1)))
        self.assertFalse(np.array_equal(pool, w))
        self.assertTrue(np.array_equal(w, fit.fit(x, y, t, x - y)))

    def test_unchanged_loss_weight(self):
        import numpy as np

        rng = np.random.default_rng(82)
        x = rng.standard_normal((24, 50))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y = rng.integers(m.n.K, size=24)
        a = m.c.prior.solve(x, y)
        b = fit.fit(x, x, np.eye(m.n.K)[y], penalty=m.c.prior.RIDGE)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_permutation(self):
        groups = m.c.groups()
        kept = list(range(384))
        perm = fit.shuffle(kept, groups)
        self.assertEqual(sorted(perm), kept)
        self.assertTrue(
            all(
                i != j and groups[i] == groups[j]
                for i, j in zip(kept, perm, strict=True)
            )
        )

    def test_intersection_counts(self):
        a, b = r.p.TEST
        arms = {a: ({1, 2}, {4}), b: ({1, 3}, {5})}
        with patch.object(r, "sets", side_effect=lambda x: x):
            self.assertEqual(r.intersect(arms), ({1}, set()))
            with self.assertRaises(ValueError):
                r.intersect({b: arms[b]})
        self.assertEqual(r.counts({1, 2, 4}, {2, 3}), (3, 2, 1, 1, 2))

    def test_commands(self):
        jobs = list(m.jobs())
        self.assertEqual(len({j.key for j in jobs}), 10)
        self.assertEqual(len({j.marker for j in jobs}), 10)
        self.assertEqual(jobs[1].command[-1], "--action-backends")
        self.assertEqual(jobs[2].command[-1], "--action-port")
        self.assertEqual(jobs[-1].command[-1], fit.RESET)
        self.assertEqual(fit.head(fit.BASE), fit.head(fit.RESET))
        self.assertNotEqual(m.cpu().marker(r.p.FRESH), m.e.marker(r.p.FRESH))
