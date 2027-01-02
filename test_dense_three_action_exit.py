import unittest

import dense_three_action_exit_report as r

f, t, a, q, p = r.f, r.t, r.a, r.q, r.p
e = r.replay


class EarlyExits(unittest.TestCase):
    def test_split_and_interactive_prompts(self):
        self.assertTrue(a.validate())
        self.assertEqual(len(set(t.inputs(t.GPU))), 1152)
        self.assertEqual(len(set(t.inputs(t.CPU))), 96)
        self.assertFalse(set(t.inputs(t.GPU)) & set(a.previous.requests()))
        self.assertFalse(set(t.inputs(t.GPU)) & set(t.inputs(t.CPU)))
        self.assertNotEqual(
            a.r.reference(a.TEST[0]).ROOT, a.fresh().reference(a.TEST[0]).ROOT
        )
        with self.assertRaises(ValueError):
            f.labels(a.TEST[0])
        with self.assertRaises(ValueError):
            e.marker(a.TRAIN)

    def test_physical_conditions(self):
        for code in (a.program(a.n.runner.TOOLS), t.program(a.n.runner.TOOLS)):
            self.assertIn("probe.count==", code)
        self.assertIn("site:{3,6,8,10}", a.program(a.n.runner.TOOLS))
        self.assertIn("layer==depth-1", t.program(a.n.runner.TOOLS))
        self.assertEqual(t.z.DEPTH[4], 4)
        self.assertNotIn(4, a.z.DEPTH)
        for device in (t.CPU, t.GPU):
            order = t.settings(device)
            self.assertEqual(order[0], t.condition(device, len(order)))
            self.assertEqual({d for d, _ in order}, set(a.DEPTHS))
            self.assertIn(t.marker(device, len(order)), list(r.milestones()))
        jobs = list(e.jobs())
        self.assertEqual(len(jobs), 32)
        self.assertEqual(len({v.marker for v in jobs}), len(jobs))
        self.assertEqual(len({v.key for v in jobs}), len(jobs))
        self.assertEqual(jobs[-1].command[-2:], (e.SCRIPT.name, a.TEST[-1]))

    def test_ridge_equivalence_with_changed_metric(self):
        import numpy as np

        g = np.random.default_rng(151)
        X, Y = g.standard_normal((25, 6)), g.standard_normal((25, 3))
        U = np.eye(6)[[0, 3]]
        Z = X - X.mean(0)
        for basis in (None, U):
            penalty = np.eye(6)
            if basis is not None:
                penalty[[0, 3], [0, 3]] = 1 / (1 + f.GAIN)
            solution = np.linalg.solve(
                Z.T @ Z + penalty * f.ALPHA, Z.T @ (Y - Y.mean(0))
            )
            w = f.fit(X, Y, basis)
            np.testing.assert_allclose(w[:, :-1].T, solution, atol=1e-6)
            np.testing.assert_allclose(
                w[:, -1], Y.mean(0) - X.mean(0) @ solution, atol=1e-6
            )

    def test_pair_signs_and_swap_rollback(self):
        import numpy as np

        X = np.array(
            [[1.0, 2.0, 3.0], [0.0, 2.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
        )
        labels = np.array([0, 1, 0, 1])
        indices = np.array([[0, 1], [2, 3]])
        normal = f.contrast([X, X], labels, indices, np.ones(2))
        wrong = f.contrast([X, X], labels, indices, np.array([1.0, -1.0]))
        self.assertEqual(normal.shape, (1, 3))
        np.testing.assert_allclose(normal @ wrong.T, 0, atol=1e-12)
        part = e.exchange(X, normal)
        other = e.exchange(X, normal, True)
        np.testing.assert_allclose(e.exchange(part, normal), X, atol=1e-12)
        np.testing.assert_allclose(e.exchange(other, normal, True), X, atol=1e-12)
        np.testing.assert_allclose(part + other - X, X[[1, 0, 3, 2]], atol=1e-12)
        with self.assertRaises(ValueError):
            e.exchange(X[:-1], normal)

    def test_direction_and_offset_are_different(self):
        x, y = [v for v in a.panel(a.TRAIN) if v.skill == q.MATH][:2]

        def logits(v):
            scores = [-10.0] * len(p.ACTIONS)
            scores[p.ACTIONS.index(x.target)] = v
            scores[p.ACTIONS.index(y.target)] = 0.0
            return scores

        one = {(x.skill, x.pair)}
        self.assertEqual(
            r.decompose([x, y], [logits(3.0), logits(1.0)]), [one, set(), set(), set()]
        )
        self.assertEqual(r.decompose([x, y], [logits(2.0), logits(-1.0)]), [one] * 4)
        self.assertEqual(r.decompose([x, y], [logits(-2.0), logits(1.0)]), [set()] * 4)
        with self.assertRaises(ValueError):
            r.decompose([y, x], [logits(1.0), logits(-1.0)])

    def test_unearned_observation_excluded(self):
        x, y = [v for v in a.panel(a.TRAIN) if v.skill == q.SEARCH][:2]
        other = next(v for v in p.ACTIONS if v.startswith("LOOKUP ") and v != x.move)
        actions = [(v, 1, True) for v in [other, x.target, y.target]]
        result = t.play([x, y], actions)
        self.assertEqual(result[2], [])
        self.assertTrue(all(v == (False, False) for v in result[0].values()))
        scores = [[float(a == name) for name in p.ACTIONS] for a, _, _ in actions]
        stages = r.decompose([x, y], scores)
        self.assertEqual(len(stages[2]), 1)
        self.assertEqual(len(stages[3]), 0)
        with self.assertRaises(ValueError):
            t.play([x, y], actions[:-1])

    def test_same_case_intersection(self):
        def episode(drop):
            return (
                {
                    (k, i, j): (True, (k, i, j) != drop)
                    for k in q.SKILLS
                    for i in range(2)
                    for j in (0, 1)
                },
            )

        data = {0: episode((q.MATH, 0, 0)), 1: episode((q.ORDER, 0, 1))}
        right, both = r.outcomes(data, [0, 1], 2)
        self.assertEqual(len(right), 26)
        self.assertEqual(len(both), 12)
        self.assertNotIn((q.ORDER, 0), both)
        self.assertEqual(r.difference(both, both, 2), (12, 0, 0, 0, 0, 0))
        with self.assertRaises(ValueError):
            r.outcomes(data, [0, 1], 3)
