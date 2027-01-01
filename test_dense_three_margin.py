import unittest
from itertools import product

import numpy as np

import dense_three_margin_report as r

f = r.fit
m = f.model
t = r.test


class MarginTraining(unittest.TestCase):
    def setUp(self):
        self.keys = list(
            product(
                ["task"], range(4), *(range(2) for _ in range(4)), ("word", "ab", "ba")
            )
        )
        n = len(self.keys)
        rng = np.random.default_rng(11020)
        self.rng = rng
        self.x = rng.normal(size=(4, n, 18))
        self.h = rng.normal(size=(4, n, 8))
        self.guard = rng.normal(size=(3, 18))
        self.w = rng.normal(size=(18, 8))
        self.votes = rng.choice([-1.0, -0.5, 0.5, 1.0], size=n)
        self.original = rng.choice([-1, 0, 1], size=n)
        self.args = (
            self.x,
            self.h,
            self.w,
            self.guard,
            self.keys,
            self.votes,
            self.original,
        )

    def test_linked_and_protection(self):
        n = len(self.keys)
        links = m.groups(self.keys)
        self.assertEqual(links.shape, (n // 4, 32))
        np.testing.assert_array_equal(np.bincount(links.ravel()), 2)
        for row in links:
            self.assertEqual(len({self.keys[i % n][:2] for i in row}), 1)
            self.assertEqual(len({self.keys[i % n][-1] for i in row}), 1)
            self.assertEqual(len({self.keys[i % n][2:4] for i in row}), 2)
            self.assertEqual({i // n for i in row}, set(range(4)))
        signed, protect, other = m.targets(self.keys, self.votes, self.original)
        for i, k in enumerate(self.keys):
            self.assertEqual(
                signed[i], self.votes[i] * (2 * k[5] - 1) * (-1 if k[6] == "ba" else 1)
            )
            self.assertEqual(
                protect[i], self.votes[i] * self.original[i] * (2 * k[5] - 1) > 0
            )
        self.assertFalse(np.array_equal(protect, other))
        for d, c in product(range(2), ("word", "ab", "ba")):
            take = [i for i, k in enumerate(self.keys) if k[-2:] == (d, c)]
            self.assertEqual(protect[take].sum(), other[take].sum())
        with self.assertRaises(ValueError):
            m.groups(self.keys[:-1])
        with self.assertRaises(ValueError):
            m.targets(self.keys, self.votes[:-1], self.original)

    def test_gradient(self):
        v, agree, _ = m.targets(self.keys, self.votes, self.original)
        n = len(v)
        rng = self.rng
        features = m.design(rng.normal(size=(n, 14)))[0]
        theta = rng.normal(size=14 * 8)
        for index in (None, m.groups(self.keys)):
            args = (
                features,
                self.h.reshape(n, 8),
                0.71,
                0.4,
                v,
                0.5 * (1 + agree),
                index,
            )
            _, gradient = m.objective(theta, *args)
            for _ in range(4):
                d = rng.normal(size=theta.size)
                a, b = [
                    m.objective(theta + step * d, *args)[0] for step in (1e-5, -1e-5)
                ]
                np.testing.assert_allclose(
                    (a - b) / 2e-5, gradient @ d, atol=2e-6, rtol=2e-6
                )

    def test_strong_reproduction(self):
        files, info = m.learn(*self.args)
        second = t.fit.model.learn(*self.args, arms=(m.KEEP,))[0]
        np.testing.assert_array_equal(files[m.DAMP], second[m.KEEP])
        self.assertEqual(m.RIDGE, 0.001)
        self.assertEqual(t.fit.model.RIDGE, 1.0)
        for a in m.EDITS:
            self.assertLess(info[a][1], info[a][0])
            np.testing.assert_allclose(self.guard @ (files[a] - self.w), 0, atol=1e-4)

    def test_without_test_votes(self):
        arms = (m.DAMP,)
        held = f.crossfit(*self.args, arms=arms)[0]
        first = np.array([k[1] == 0 for k in self.keys])
        self.votes[first] *= -1
        self.original[first] = 0
        new = f.crossfit(*self.args, arms=arms)[0]
        for a in (f.FULL, m.DAMP):
            np.testing.assert_array_equal(held[a][:, first], new[a][:, first])

    def test_loss_partition(self):
        x = ({1, 2, 4}, {1, 3, 4})
        y = ({1, 3}, {2, 3})
        # A wrong sign on a correct reply must not explain failure on the other one.
        self.assertEqual(r.partition({1, 2, 3, 4}, x, y), ({2, 3, 4}, {4}, {2, 3}))

    def test_trials(self):
        jobs = [
            *f.jobs(),
            *t.controls.jobs(),
            *t.jobs(),
            *t.transfer(t.trial.TOOLS),
            *t.transfer(t.trial.REPLAY),
        ]
        self.assertEqual(len(jobs), 68)
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        previous = {old.marker for old in t.earlier.jobs()}
        for j in t.jobs():
            p, c, a = j.command[-3:]
            self.assertIn(t.earlier.fresh.marker(p, c, f.RESET), j.requires)
            self.assertIn(t.fit.marker(c), j.requires)
            self.assertEqual(t.fresh.marker(p, c, a), j.marker)
            self.assertNotIn(j.marker, previous)
            stage = t.fresh.stage(p, c)
            if a not in (t.trial.BASE, f.RESET):
                self.assertEqual(stage.fit.head(a), t.fit.head(c, a))
            else:
                self.assertEqual(stage.fit.head(a), stage.fit.head(t.trial.BASE))
        self.assertIs(t.fresh.previous, t.trial)
        self.assertIsNot(t.fresh, t.earlier.fresh)


if __name__ == "__main__":
    unittest.main()
