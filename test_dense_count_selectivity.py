import itertools
import unittest
from collections import Counter

import dense_count_selectivity_report as r

t, s, f = r.t, r.panel, r.t.f


class Structures(unittest.TestCase):
    def test_canonical(self):
        rows = (1, 9, 13)
        sig = s.canonical(rows)
        for order in itertools.permutations(rows):
            for perm in itertools.permutations(range(4)):
                moved = [
                    sum((v >> j & 1) << k for k, j in enumerate(perm)) for v in order
                ]
                self.assertEqual(sig, s.canonical(moved))
        self.assertEqual(len(s.structures()), 18)

    def test_partition(self):
        sets = []
        for ix, block in [(s.FIT, s.cases()[:384]), (s.TEST, s.cases()[384:768])]:
            self.assertEqual(
                Counter(q["gold"] for q, _ in block), dict.fromkeys("ABCD", 96)
            )
            keys = {s.signature(q) for q, _ in block}
            self.assertEqual(keys, {s.structures()[j] for j in ix})
            sets.append(keys)
            for j, (q, values) in enumerate(block):
                self.assertEqual(values, s.counts(q))
                self.assertEqual(values.count(1), 1)
                self.assertEqual(q["gold"], "ABCD"[values.index(1)])
                self.assertEqual(
                    list(s.statements(q)), list(s.statements(block[j ^ 4][0]))
                )
                self.assertEqual(q["gold"], block[j ^ 2][0]["gold"])
                self.assertNotEqual(q["gold"], block[j ^ 1][0]["gold"])
                self.assertEqual(
                    sum(a != b for a, b in zip(values, block[j ^ 2][1], strict=True)), 2
                )
                self.assertEqual(
                    [a + b for a, b in zip(values, block[j ^ 1][1], strict=True)],
                    [
                        2 * sum(row >> k & 1 for row in list(s.statements(q))[:3]) + 1
                        for k in range(4)
                    ],
                )
        self.assertFalse(sets[0] & sets[1])

    def test_copy(self):
        for j, (q, n) in enumerate(s.cases()[768:]):
            other = s.cases()[384 + 2 * j][0]
            self.assertEqual(
                q["user"].splitlines()[:-1], other["user"].splitlines()[:-1]
            )
            self.assertEqual(q["gold"], q["user"].splitlines()[4].split("[")[1][0])
            self.assertIsNone(n)

    def test_jobs(self):
        jobs = [v for a in s.h.PARENTS for v in t.jobs(a)]
        self.assertEqual(len({v.key for v in jobs}), len(jobs))
        self.assertEqual(len({v.marker for v in jobs}), len(jobs))
        for a in s.h.PARENTS:
            chain = [v for v in t.jobs(a) if v.marker != s.READY]
            for i, j in itertools.pairwise(chain):
                self.assertIn(i.marker, j.requires)
            for v in chain:
                if v.marker != t.learned(a):
                    self.assertIn("memory_watch.py", v.command)


class Edit(unittest.TestCase):
    def test_peak(self):
        import numpy as np

        x = np.ones((10, f.HIDDEN))
        x[:, 4] = 0.5
        x[:, 6] = 0.0
        x[9, 6] = 1
        W = np.ones((1, f.HIDDEN))
        self.assertEqual(f.select(x, W)[0], 6)
        self.assertEqual(t.peak_slots(x, W)[0], 4)

    def test_calibration(self):
        import numpy as np

        rng = np.random.default_rng(813)
        z = rng.normal(size=(896, 32))
        end = rng.normal(size=(384, 32))
        act = rng.normal(size=(896, 12))
        gain = rng.random(32) + 0.5
        read = rng.normal(size=(4, 32))
        out = rng.normal(size=(32, 12))
        args = (z, end, gain, read, act, out)
        old = f.design(*args)
        new = t.rich_design(*args, f.labels()[0])
        for u, v in (
            (new[t.ANSWER], old[f.DIRECT]),
            (new[t.RICH], t.damp(old[f.COUNT])),
        ):
            for x, y in zip(u, v, strict=True):
                np.testing.assert_allclose(x, y, atol=1.0e-12)
        with self.assertRaises(ValueError):
            t.rich_design(*args, np.zeros((384, 4)))

    def test_damping(self):
        import numpy as np

        u = np.array([[8.0, 1.0, 2.0, 0.0]]).T
        z = np.zeros((4, 1))
        g = np.vstack([u, -u, z])
        v = np.vstack([u, u, z])
        w = np.ones((10, 12))
        gate, up, down = t.damp((g, v, w))
        np.testing.assert_array_equal(gate, g / 4)
        np.testing.assert_array_equal(up, 4 * v)
        np.testing.assert_array_equal(down, w)
        self.assertLess(
            abs((f.silu(-10 + 2) - f.silu(-10 - 2)) * 32),
            abs((f.silu(-10 + 8) - f.silu(-10 - 8)) * 8),
        )


class Scores(unittest.TestCase):
    def test_logic(self):
        def score(q):
            k = r.x.CODES[r.x.LETTERS.index(q["gold"])]
            return [0.0] * 8 + [k, 1.0]

        rows = [score(q) for q, _ in s.cases()]
        rows.extend(rows[:256])
        values, copy = r.logic(rows, s.cases())
        self.assertEqual(r.preferences(rows, s.cases()), [0, 384, 0, 0, 0, 0, 0, 112])
        self.assertEqual(values, [384, 384, 384, 192, 48, 192, 0, 192, 0])
        self.assertEqual(sum(copy), 192)
        rows[384] = rows[385]
        self.assertEqual(
            r.logic(rows, s.cases())[0], [384, 384, 383, 191, 47, 191, 1, 191, 1]
        )
        self.assertEqual(
            r.copies([True, True, False, False], [False, True, True, True]), [3, 1, 2]
        )

    def test_pass(self):
        values = {m: [384, 380, 100, 20, 1, 0, 5, 0, 6] for m in t.ORDER}
        checks = {m: [80, 0, 0, 0, 1, 13, 0, 1] for m in t.ORDER}
        values[t.RICH] = [384, 384, 110, 21, 2, 0, 4, 0, 5]
        self.assertTrue(r.passed(values, checks))
        for j in (1, 3, 6):
            checks[t.RICH][j] = 1
            self.assertFalse(r.passed(values, checks))
            checks[t.RICH][j] = 0
        for j in (3, 4, 6, 8):
            old = values[t.RICH][j]
            values[t.RICH][j] = values[t.f.COUNT][j]
            self.assertFalse(r.passed(values, checks))
            values[t.RICH][j] = old
        del values[t.RESTORE]
        with self.assertRaises(ValueError):
            r.passed(values, checks)
