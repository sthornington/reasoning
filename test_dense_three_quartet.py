import unittest
from itertools import product

import numpy as np

import dense_three_quartet_fit as driver

m, f = driver.model, driver.fit


class Quartets(unittest.TestCase):
    def setUp(self):
        self.keys = list(
            product(
                ["task"], range(8), *(range(2) for _ in range(4)), ("word", "ab", "ba")
            )
        )
        self.rng = np.random.default_rng(2127)
        self.rng.shuffle(self.keys)
        self.n = len(self.keys)
        self.s = m.probe.targets(self.keys)[:, -1]

    def test_rotate_matching(self):
        for rotate in (False, True):
            groups = m.assignment(self.keys, rotate)
            np.testing.assert_array_equal(
                np.sort(groups.ravel()), np.arange(4 * self.n)
            )
            for i in groups:
                subset = [self.keys[j % self.n] for j in i]
                self.assertEqual(len(set(i // self.n)), 1)
                self.assertEqual(len({k[4:] for k in subset}), 1)
                self.assertEqual(len({k[1] for k in subset}), 4 if rotate else 1)
                self.assertEqual(
                    [(k[2 + k[4]], k[3 - k[4]]) for k in subset],
                    [(0, 0), (0, 1), (1, 0), (1, 1)],
                )
        with self.assertRaises((KeyError, ValueError)):
            m.assignment(self.keys[:-1])

    def test_penalties(self):
        ids = m.assignment(self.keys)
        self.assertEqual(m.penalties(self.s, m.BOTH, ids)[0], 0)
        for x, target in [
            (np.ones_like(self.s), m.OFFSET),
            (m.probe.targets(self.keys)[:, 4], m.IGNORE),
        ]:
            for mode in (m.IGNORE, m.OFFSET, m.BOTH):
                val, grad = m.penalties(x, mode, ids)
                expected = x if mode in (target, m.BOTH) else x * 0
                np.testing.assert_array_equal(grad, expected)
                self.assertEqual(val, expected @ expected / 2)

    def test_gradients(self):
        y, change = self.rng.normal(size=(2, len(self.s)))
        for mode in m.EDITS[1:]:
            ids = m.assignment(self.keys, mode == m.ROTATE)
            args = (self.s, np.ones_like(self.s), (mode, ids))
            derivative = m.loss(y, *args)[1] @ change
            a, b = [m.loss(y + step * change, *args)[0] for step in (1e-5, -1e-5)]
            self.assertAlmostEqual(derivative, (a - b) / 2e-5, places=6)

    def test_cutoff_diagnostic(self):
        s = self.s.reshape(4, -1)
        self.assertEqual(m.measure(s, self.keys), [192, 96, 96, 96, 0, 0])
        self.assertEqual(m.measure(s + 2, self.keys), [192, 96, 0, 96, 96, 0])
        self.assertEqual(m.measure(-s, self.keys), [0] * 6)
        v = s.copy()
        v[0, :] += 2
        self.assertEqual(m.measure(v, self.keys), [192, 96, 0, 96, 96, 0])
        v[0, 0] = np.nan
        with self.assertRaises(ValueError):
            m.measure(v, self.keys)

    def test_independent_prediction(self):
        n, d = self.n, 14
        x = self.rng.normal(size=(4, n, d))
        h = self.rng.normal(size=(4, n, 8))
        w = self.rng.normal(size=(d, 8))
        guard = self.rng.normal(size=(2, d))
        votes = self.rng.choice([-1.0, 0.0, 1.0], size=n)
        original = self.rng.choice([-1, 0, 1], size=n)
        args = x, h, w, guard, self.keys, votes, original
        held, files, _ = f.crossfit(*args)
        ref = driver.previous.fit.model.learn(*args, arms=(m.MEAN,))[0]
        np.testing.assert_array_equal(files[m.MEAN], ref[m.MEAN])
        self.assertEqual(len({a.tobytes() for a in files.values()}), len(files))
        for a in f.EDITS:
            np.testing.assert_allclose(guard @ (files[a] - w), 0, atol=1e-4)
        mask = np.array([k[1] % 4 == 0 for k in self.keys])
        votes[mask] *= -1
        original[mask] = 0
        j = np.flatnonzero(mask)[0]
        x[:, j] *= -2
        h[:, j] += 5
        new = f.crossfit(*args)[0]
        mask[j] = False
        for a in f.METHODS:
            np.testing.assert_array_equal(new[a][:, mask], held[a][:, mask])


if __name__ == "__main__":
    unittest.main()
