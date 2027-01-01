import unittest

import numpy as np

import dense_three_donor as d


class DonorChecks(unittest.TestCase):
    def test_controlled_swaps(self):
        x = (
            np.random.default_rng(41)
            .normal(size=(d.BATCH, len(d.SITES), d.probe.D))
            .astype("<f4")
        )
        for mode in d.ARMS[1:-1]:
            site, raw = d.patch(x, mode)
            delta = np.frombuffer(raw, dtype="<f4").reshape(d.BATCH, -1)
            src = x[:, d.SITES.index(site)]
            np.testing.assert_array_equal(delta[::2], -delta[1::2])
            if mode == d.SHUFFLE:
                _, true = d.patch(x, str(site))
                perm = np.frombuffer(true, dtype="<f4").reshape(d.BATCH, -1)
                self.assertNotEqual(raw, true)
                np.testing.assert_array_equal(
                    np.sort(delta, axis=1), np.sort(perm, axis=1)
                )
            else:
                np.testing.assert_allclose(
                    src + delta, src[np.arange(d.BATCH) ^ 1], atol=1e-6
                )
        self.assertRaises(ValueError, d.patch, x[1:], "65")
        self.assertRaises(ValueError, d.patch, x, "33")

    def test_teacher_never_observes_test_cases(self):
        qs = d.questions()
        self.assertEqual(len(qs), 384)
        self.assertEqual({q.code for q in qs}, {"word"})
        self.assertFalse(
            {q.prompt for q in qs} & {q.prompt for q in d.data.questions(d.data.REPEAT)}
        )
        self.assertEqual(d.COUNT % d.BATCH, 0)
        self.assertLessEqual(d.BATCH, 16)
        for k in range(0, d.COUNT, 2):
            a, b = qs[k : k + 2]
            self.assertEqual((a.group, a.direction), (b.group, b.direction))
            self.assertNotEqual(a.side, b.side)
        self.assertEqual(d.job().marker, d.READY)
        self.assertIn(d.data.READY, d.job().requires)
