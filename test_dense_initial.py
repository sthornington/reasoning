import itertools
import unittest

import dense_initial_metrics as i

n, t, f = i.n, i.t, i.f


class InitialEdit(unittest.TestCase):
    def test_separate_anchor_from_protected_set(self):
        import numpy as np

        rng = np.random.default_rng(1099)
        data = rng.normal(size=(7, 6, 70))
        data[:, 0] = data[0, 0]
        anchor, d = f.directions(data)
        other = data[:, 1:].reshape(-1, 70)
        self.assertAlmostEqual(d[f.PROTECT] @ anchor, 1)
        self.assertAlmostEqual(d[f.PLAIN] @ anchor, 1)
        self.assertAlmostEqual(d[f.SHAM] @ anchor, 0)
        self.assertAlmostEqual(np.linalg.norm(d[f.PROTECT]), np.linalg.norm(d[f.SHAM]))
        self.assertLess(
            np.linalg.norm(other @ d[f.PROTECT]),
            1e-4 * np.linalg.norm(other @ d[f.PLAIN]),
        )
        a = rng.normal(size=(5, 70)).astype("<f2")
        b = rng.normal(size=(11, 5)).astype("<f2")
        updates = f.edits(data, a)
        diag = {arm: f.diagnostics(data, a, b, w) for arm, w in updates.items()}
        self.assertLess(diag[f.PROTECT][0], 1e-5)
        self.assertLess(diag[f.PLAIN][0], 1e-5)
        self.assertAlmostEqual(diag[f.SHAM][0], 1, places=2)
        self.assertLess(diag[f.PROTECT][1], diag[f.PLAIN][1])
        self.assertAlmostEqual(diag[f.PROTECT][-1] / diag[f.SHAM][-1], 1, places=2)

    def test_unusable_states(self):
        import numpy as np

        for data in (
            np.ones((1, 5, 3)),
            np.zeros((1, 6, 2)),
            np.full((3, 6, 8), np.nan),
        ):
            with self.assertRaises(ValueError):
                f.directions(data)

    def test_both_panels_must_transfer(self):
        data = {
            k: {
                arm: {s: [r] for s in i.m.SETS}
                for arm, r in ((f.PROTECT, 0.75), (f.SHAM, 0.3))
            }
            for k in i.e.LAYOUTS
        }
        self.assertTrue(i.transfers(data))
        data[i.e.LAYOUTS[-1]][f.SHAM]["reasoning"][0] = 0.75
        self.assertFalse(i.transfers(data))

    def test_every_export_is_measured_and_rolled_back(self):
        self.assertIn("ffn_swiglu-2", f.cap.code())
        self.assertNotIn("WIDTH", f.cap.code())
        self.assertIn("==5888", f.cap.code())
        self.assertEqual(len(list(f.cap.jobs())), 3)
        self.assertEqual(f.job().requires, tuple(f.cap.marker(k) for k in i.e.LAYOUTS))
        for k in i.e.LAYOUTS:
            self.assertEqual(t.path(k, t.RESTORE), t.path(k, n.RESET))
            for arm in f.ARMS:
                self.assertEqual(t.path(k, arm), f.path(k, arm))
        for mode in t.MODES:
            original = {j.marker for j in t.jobs(mode)}
            jobs = list(t.jobs(mode, first=True))
            self.assertEqual(len({j.marker for j in jobs}), 8)
            self.assertFalse(original.intersection(j.marker for j in jobs))
            for j in jobs:
                self.assertIn(f.DONE, j.requires)
            for a, b in itertools.pairwise(jobs):
                self.assertIn(a.marker, b.requires)
        self.assertIn(list(t.jobs(t.v.TRACE, first=True))[-1].marker, i.job().requires)
