import unittest

import numpy as np

import dense_reasoning_choice as m

f = m.f


class Decision(unittest.TestCase):
    def setUp(self):
        self.pairs = np.arange(12).reshape(-1, 2)
        self.groups = [0, 0, 1, 1, 1, 1]
        self.y = np.tile([0, 1], 6)
        self.y[2:4] = [1, 0]
        self.x = np.stack(
            (1 - 2 * self.y, np.ones(12), np.tile([1, -1, -1, 1], 3)), axis=1
        ).astype(float)
        self.legal = np.tile([True, True, False], (12, 1))
        self.z = np.zeros_like(self.legal, dtype=float)

    def test_alignment_and_job_dependencies(self):
        self.assertEqual(
            m.c.targets([[5], [5, 6], [5, 6, 7], [4], [4, 3]]), [6, 7, 2, 3, 2]
        )
        work = [m.c.job(), *m.jobs()]
        index = {v.marker: i for i, v in enumerate(work)}
        self.assertEqual(len(work), 20)
        self.assertEqual(len(index), len(work))
        for i, v in enumerate(work):
            self.assertTrue(all(index[k] < i for k in v.requires if k in index))
        self.assertIsNot(m.runtime(), m.e)
        self.assertIs(m.runtime().pack, m)
        self.assertIn("k<8", m.c.source())

    def test_no_self_product_and_pair_symmetry(self):
        y, pairs, x = self.y, self.pairs, self.x
        value = f.stability(x, pairs, y, 3, self.groups)
        self.assertGreater(value[0], value[2])
        self.assertEqual(value[1], 0)
        np.testing.assert_allclose(
            value, f.stability(x, pairs[:, ::-1], y, 3, self.groups)
        )
        only = x * 0
        only[0, 0] = 1
        np.testing.assert_allclose(f.stability(only, pairs, y, 3, self.groups), 0)
        with self.assertRaises(ValueError):
            f.orientation(pairs, y * 0, 3)
        with self.assertRaises(ValueError):
            f.stability(x, pairs, y, 3, list(range(len(pairs))))

    def test_format_margin(self):
        z = np.array([[5.0, 4.0, 1.0], [2.0, 1.0, 1.0]])
        mask = self.legal[:2]
        ids = np.array([50, 60, 70])
        rivals = np.array([[50, 60, 99], [50, 80, 60]])
        scores = np.array([[5.0, 4.0, 3.0], [2.0, 1.5, 1.0]])
        delta = f.common(z, mask, rivals, scores, ids)
        np.testing.assert_allclose(delta, [[0.5, 0.5, 0], [2, 2, 0]])
        with self.assertRaises(ValueError):
            f.common(z, mask, rivals[:, :1], scores[:, :1], ids)

    def test_decision_and_identical_norm_control(self):
        rng = np.random.default_rng(23)
        x = self.x + rng.normal(0, 0.03, self.x.shape)
        basis = rng.normal(size=(3, 13))
        # Simpler controlled features with some noise to avoid zero sham.
        updates = f.proposals(
            x,
            self.y,
            self.legal,
            self.pairs,
            self.groups,
            basis,
            self.z,
            self.legal.astype(float),
        )
        base = updates["response"]
        fmt = x @ base.T @ basis.T
        np.testing.assert_allclose(fmt[:, 0], fmt[:, 1], atol=1e-10)
        move = updates["decision"] - base
        control = updates["scrambled"] - base
        self.assertAlmostEqual(np.linalg.norm(move), np.linalg.norm(control))
        signs = f.reversed_half(self.groups)
        self.assertEqual(signs[:2].sum(), 0)
        self.assertEqual(signs[2:].sum(), 0)
        scores = x @ move.T @ basis.T
        self.assertEqual(m.counts(scores, self.legal, self.y, self.pairs), [12, 6])
        both = f.contrast(x, self.y, self.legal, self.pairs, self.z, self.groups)
        opposite = f.contrast(
            x, self.y, self.legal, self.pairs[:, ::-1], self.z, self.groups
        )
        np.testing.assert_allclose(both, opposite)
        with self.assertRaises(ValueError):
            f.limit(np.zeros(1))


class Probe(unittest.TestCase):
    def test_counterfactual_and_placebo(self):
        import dense_reasoning_choice_swap as v

        labels = [0, 1, 0, 1]
        self.assertEqual(v.donors(labels), [2, 3, 0, 1])
        with self.assertRaises(ValueError):
            v.donors([0, 1, 2, 3])
        x = [0.0, 1.0, -1.0]
        a, z = v.replace(x, [2.0, 4.0, 3.0], [8.0, 9.0, -7.0], [0, 2])
        self.assertEqual(list(a), [2.0, 1.0, 3.0])
        self.assertEqual(z[1], 1.0)
        self.assertAlmostEqual(
            np.linalg.norm(np.array(a) - x), np.linalg.norm(np.array(z) - x), places=5
        )
        with self.assertRaises(ValueError):
            v.replace(x, x, x, [0, 1])
        stats = v.summarize([[(0, 1, 1.0), (1, 1, 2.0), (2, 0, -1.0)]] * 48)
        self.assertEqual(stats, [1.0, 2.0, -1.0, 3.0, 3.0, 3.0, 24, 24, 24, 0])
        self.assertIn("donors[2*row+j]", v.source())
        self.assertEqual(len(list(v.jobs())), 3)

    def test_exit_clause_order_and_assignment_are_independent(self):
        import dense_reasoning_choice_game as g

        all_requests = []
        for form in g.b.FORMS:
            cases = [g.cases(k, form) for k in g.LAYOUTS]
            for group in cases:
                all_requests.extend(g.q.first(group))
                all_requests.extend(map(g.q.follow, group))
                opening = [(u.move, 2, True) for u in group[::2]]
                self.assertEqual(len(g.q.advance(group, opening)), 48)
                self.assertEqual(g.q.advance(group, [("?", 2, True)] * 24), [])
                self.assertTrue(
                    all(
                        x[1]
                        for x in g.q.score(
                            group, opening, [(u.target, 2, True) for u in group]
                        ).values()
                    )
                )
            for plain, flip, rev, both in zip(*cases, strict=True):
                self.assertEqual(plain.target, rev.target)
                self.assertEqual(flip.target, both.target)
                self.assertNotEqual(flip.target, plain.target)
                self.assertEqual(
                    g.RULE.findall(flip.user)[::-1], g.RULE.findall(both.user)
                )
                self.assertEqual(
                    g.RULE.findall(rev.user)[::-1], g.RULE.findall(plain.user)
                )
                self.assertEqual(
                    len(
                        {
                            (v.system, v.move, v.observation)
                            for v in (plain, flip, rev, both)
                        }
                    ),
                    1,
                )
        self.assertEqual(len(set(all_requests)), 864)
        self.assertEqual(g.teacher().requires, tuple(k.marker for k in g.students()))
