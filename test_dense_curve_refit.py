import unittest

import dense_curve_refit as f


class NativeRefit(unittest.TestCase):
    def test_complements(self):
        import numpy as np

        a, b = f.fit.prior.A, f.fit.prior.B
        base = {a: np.zeros((32, 17)), b: np.zeros((5, 32)), "other": np.arange(4)}
        new = {k: v.copy() for k, v in base.items()}
        new[a][4:19] = 2
        new[b][:, 4:19] = 3
        v = f.splice(base, new, slice(4, 6))
        r = f.splice(base, new, slice(6, 19))
        self.assertEqual(int(v[a].sum()), 68)
        self.assertEqual(int(v[b].sum()), 30)
        rebuilt = f.splice(v, r, slice(6, 19))
        for k, val in new.items():
            np.testing.assert_array_equal(rebuilt[k], val)
        new[b][:, 2] = 1
        with self.assertRaises(ValueError):
            f.splice(base, new, slice(4, 6))
        new[b][:, 2] = 0
        new["other"][0] = 3
        with self.assertRaises(ValueError):
            f.splice(base, new, slice(4, 6))

    def test_gates(self):
        def stats(n):
            return {
                "valid": set(range(n)),
                "solved": set(range(n)),
                "conflict": set(range(n)),
            }

        m = {
            f.ORIG: stats(0),
            f.WORD: stats(8),
            f.REST: stats(3),
            f.FULL: stats(7),
            f.SHAM: stats(6),
            f.source.PARENT: stats(12),
        }
        self.assertEqual(f.passes(m), (True, -4, True, False))
        m[f.FULL] = stats(12)
        m[f.SHAM] = stats(12)
        self.assertEqual(f.passes(m), (True, 1, False, True))

    def test_rollback(self):
        alljobs = list(f.jobs())
        self.assertEqual(len(alljobs), 7)
        self.assertTrue(all(j.marker in alljobs[-1].requires for j in alljobs[:-1]))
        self.assertIn(f.ORIG, f.stage().ORDER)
        self.assertEqual(f.marker(f.ORIG), f.source.marker(f.ORIG))
        self.assertEqual(f.path(f.RESET), f.path(f.ORIG))
