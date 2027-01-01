import struct
import unittest

import numpy as np

import dense_three_absorb_report as r

f, e, s = r.fit, r.export, r.study


class DeeperCuts(unittest.TestCase):
    def test_normalize_surviving_sum(self):
        parts = np.array([[10.0, 7.0, 2.0], [1.0, 2.0, 3.0], [3.0, 5.0, 2.0]])
        g = parts @ parts.T
        v = f.restrict([g] * 7, (1, 2))
        np.testing.assert_allclose(v.sum((1, 2)), 1)
        d = np.array([0.5, -0.12])
        expected = (
            np.linalg.norm(d @ parts[1:]) / np.linalg.norm(parts[1:].sum(0))
        ) ** 2
        np.testing.assert_allclose(d @ v @ d, expected)
        with self.assertRaises(ValueError):
            f.restrict([np.zeros_like(g)] * 7, (0, 2))

    def test_bounds_and_signed_compensation(self):
        for sign in [-1, 1]:
            x = np.array([[sign, 0.0], [1.0, 0.0], [0.0, 1.0]])
            g = x @ x.T
            drop = np.array([True, False, False])
            price, w = f.refit(g, drop)
            np.testing.assert_allclose(w, [0, 1 + sign * f.BOUND, 1])
            self.assertAlmostEqual(price, (1 - f.BOUND) ** 2 + f.RIDGE * f.BOUND**2)
        _, w = f.refit(np.eye(3), drop)
        np.testing.assert_allclose(w, [0, 1, 1])

    def test_selection_after_refitting(self):
        # Sacrificing a larger, redundant group costs less after compensation.
        x = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.1, 0.0], [0.0, 3.2, 0.0], [0.0, 0.0, 2.0]]
        )
        v = f.restrict([x @ x.T] * 7, range(4))
        kept = [(0, 1, 2, 3)] * 2
        ids, w = f.select([v, v], kept, [4, 4], 1)
        self.assertEqual(ids, [[1, 1]])
        self.assertEqual(w[0], [1.0, 1.0, 1.0, 1.0])
        self.assertGreater(w[1][2], 1)
        with self.assertRaises(ValueError):
            f.select([v, v], kept, [4, 4], 3)

    def test_controls_have_matching_support(self):
        v = [[0, 1, 1.2, 0.8], [1, 0, 1, 0]]
        options = f.variants(v)
        self.assertEqual(options[f.PLAIN], [[0, 1, 1, 1], [1, 0, 1, 0]])
        self.assertEqual(options[f.MOVED], [[0, 1.2, 0.8, 1], [1, 0, 1, 0]])
        for a, w in options.items():
            if a != f.PLAIN:
                np.testing.assert_allclose(np.sum(w, 1), np.sum(v, 1))
        self.assertEqual(options[f.LEARNED], v)

    def test_scales_codes_adapter_and_tampering(self):
        gains = [0.875, 1.25]
        for adapter in (False, True):
            raw = b"".join(
                (b"" if adapter else bytes(range(108)))
                + struct.pack("<e", j - 1.5) * (256 if adapter else 1)
                for j in range(4)
            )
            out = e.folded(raw, gains, 2, adapter)
            e.audit(raw, out, gains, 2, adapter)
            self.assertEqual(e.folded(raw, [1, 1], 2, adapter), raw)
            for j in range(4):
                n = j * 512 if adapter else j * 110 + 108
                self.assertEqual(
                    struct.unpack_from("<e", out, n)[0], (j - 1.5) * gains[j % 2]
                )
            for i in (0, -1):
                bad = bytearray(out)
                bad[i] ^= 1
                with self.assertRaises(ValueError):
                    e.audit(raw, bad, gains, 2, adapter)

    def test_loss_partition(self):
        ref = {"answer": {1, 2, 3, 4}}
        before = {"answer": {1, 2, 3, 4, 5}}
        after = {"answer": {4}, "invalid": {1, 2}, "sign": {2, 3, 4, 5}}
        self.assertEqual(r.lost_stage(before, after, ref), (3, 1, 1, 1))

    def test_fixed_five_rows_and_order(self):
        jobs = list(s.jobs())
        self.assertEqual(len(jobs), 22)
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        for p in s.PANELS:
            z = s.study().stage(p)
            for a in s.ORDER:
                self.assertEqual(
                    z.gain.head(a), f.selector.head(f.ORIGIN, f.selector.ONLY)
                )
            last = next(j for j in jobs if j.marker == s.marker(p, s.RESET))
            self.assertTrue(all(s.marker(p, a) in last.requires for a in s.ORDER[:-1]))
            self.assertIn(s.original.trial.marker(p, f.ORIGIN, s.RESET), last.requires)
        self.assertIn(s.marker(s.PANELS[0], s.RESET), jobs[-1].requires)
