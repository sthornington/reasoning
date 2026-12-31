"""Layer 22 decision measurements and layer 23 adapter arithmetic."""

from itertools import product
from unittest import TestCase

import numpy as np

import dense_scale_recipient_trial as trial
from dense_switch import CODES, Case

d = trial.d
l = d.l
a = d.a


class Readout(TestCase):
    def test_four_actions(self):
        y = np.array([0, 0, 1, 2, 0, 0, 1, 3])
        z = np.eye(4)[y]
        self.assertEqual(l.decisions(z, y), [8, 2, 4, 2, 2])
        z[0] = np.ones(4)
        self.assertEqual(l.decisions(z, y), [7, 1, 3, 2, 1])
        self.assertRaises(ValueError, l.decisions, z, y[::-1])

    def test_reversals(self):
        rows = []
        values = []
        for side, rule, key in product(range(2), range(2), CODES):
            answer = CODES[key][side ^ rule]
            rows.append(Case(str(len(rows)), "g", "test", side, rule, key, "", answer))
            premise = 2 * side - 1
            sign = (2 * rule - 1) * (-1 if key == "ba" else 1)
            values.append([sign * premise, premise, sign, 0, 0])
        z = np.array(values, dtype=float)
        self.assertEqual(l.reversal(rows, z), [[12, 6, 0, 3]] * 2)
        z[:, 1] *= -1
        self.assertEqual(l.reversal(rows, z)[1], [0, 0, 6, 0])
        z[0, 0] = np.nan
        self.assertRaises(ValueError, l.reversal, rows, z)

    def test_reader(self):
        rng = np.random.default_rng(14)
        x = rng.normal(size=(9, 19))
        y = rng.normal(size=(9, 5))
        norm = l.normalize(x)
        want = np.linalg.solve(norm.T @ norm + np.eye(19) * l.p.RIDGE, norm.T @ y)
        np.testing.assert_allclose(l.readout(x, y), want, atol=1e-10)
        np.testing.assert_allclose(l.readout(x * 7, y), want, atol=1e-10)
        self.assertRaises(ValueError, l.normalize, x * 0)

    def test_edit(self):
        rng = np.random.default_rng(4)
        width, hidden = 80, 51
        pair = [4, 47]
        old = {}
        for prefix in (a.GATE, a.UP):
            old[prefix + a.A] = rng.normal(size=(2, width)).astype("<f2")
            old[prefix + a.B] = np.zeros((hidden, 2), dtype="<f2")
        old[a.DOWN + a.A] = np.zeros((8, hidden), dtype="<f2")
        old[a.DOWN + a.B] = np.zeros((width, 8), dtype="<f2")
        train = l.normalize(rng.normal(size=(32, width)))
        guards = l.normalize(rng.normal(size=(21, width)))
        scale = rng.uniform(0.5, 1.5, size=width)
        w = rng.normal(size=(width, 2))
        value = rng.normal(size=width)
        base = [rng.normal(size=(2, width)) * 0.05 for _ in range(2)] + [
            rng.normal(size=(width, 2)) * 0.05
        ]
        expected = np.prod(train @ w, axis=1)
        protected = d.h.adjust(train, guards, w)
        for gain in (1, 0, -1, 3):
            new = d.write_pair(old, pair, base, protected, scale, value, gain)
            e, h, n, large = d.audit(
                new, pair, base, scale, train, guards, expected, value, gain
            )
            self.assertLess(e, 0.005)
            self.assertLess(h, 0.0001)
            self.assertEqual(large, 0)
            if gain:
                self.assertEqual(n, 32 if gain > 0 else 0)
            self.assertTrue(all(old[k].shape == new[k].shape for k in old))
        self.assertRaises(
            ValueError, d.write_pair, new, pair, base, protected, scale, value, 1
        )

    def test_schedule(self):
        before = list(d.v.jobs())
        self.assertEqual(set(d.job().requires), {job.marker for job in before})
        self.assertIn(l.READY, before[0].requires)
        self.assertIn(before[0].marker, before[1].requires)
        for mode in trial.MODES:
            jobs = list(trial.jobs(mode))
            self.assertEqual(len(jobs), 6)
            for item in jobs[:-1]:
                self.assertIn(item.marker, jobs[-1].requires)
                self.assertIn(d.READY, item.requires)
