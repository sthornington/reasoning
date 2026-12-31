"""Independent checks for exact hidden copies and controlled compact weight edits."""

import unittest
from importlib.util import find_spec

import dense_copy_adapter as c
import dense_copy_trial as tr


class Schedule(unittest.TestCase):
    def test_controls(self):
        work = [c.job()]
        for p in tr.t.PANELS:
            work.extend(tr.jobs(p))
        future = {j.marker for j in work}
        self.assertEqual(len(future), 37)
        for j in work:
            self.assertTrue(future.isdisjoint(j.requires))
            future.remove(j.marker)
        by_marker = {j.marker: set(j.requires) for j in work}
        for k in c.LAYOUTS:
            for panel in tr.t.PANELS:
                reset = by_marker[tr.marker(k, c.RESET, panel)]
                for arm in (*c.WRITES, c.RESET):
                    job = tr.marker(k, arm, panel)
                    self.assertIn(tr.prior.marker(k, panel), by_marker[job])
                    self.assertIn(c.DONE, by_marker[job])
                    if arm != c.RESET:
                        self.assertIn(job, reset)
                    if panel == tr.t.TRANSFER:
                        self.assertIn(tr.marker(k, arm, tr.t.BOUND), by_marker[job])

    def test_invalid_arms(self):
        with self.assertRaises(ValueError):
            c.path(c.LAYOUTS[0], c.RESET)
        with self.assertRaises(ValueError):
            tr.marker(c.pack.WIDE, c.FOLD, tr.t.BOUND)


@unittest.skipUnless(find_spec("numpy"), "Study image supplies NumPy")
class Copies(unittest.TestCase):
    def test_requires_both_rows_and_one_parent(self):
        import numpy as np

        g = np.array([[1], [1], [2], [1], [2]])
        u = np.array([[1], [2], [2], [2], [2]])
        self.assertEqual(c.match(g, u, 3), [1, 2])
        for bad in ([2, 2, 2, 2, 2], [1, 2, 2, 3, 2], [1, 2, 2, 2]):
            with self.assertRaises(ValueError):
                c.match(g, np.array(bad)[:, None], 3)
        with self.assertRaises(ValueError):
            c.match(g[[0, 1, 2, 3, 3]], u[[0, 1, 2, 3, 3]], 3)

    def test_sorted_groups_and_missing_parent(self):
        import numpy as np

        full = np.arange(24, dtype=np.float16).reshape(3, 8)
        for shift in (False, True):
            stored, count, error = c.fold(full, [4, 1, 0, 3], [3, 2, 1], shift)
            x = np.array([5, 7, 11, 17])
            original = np.array([11, 7, 0, 17, 5, 17, 0, 7])
            if shift:
                original[[5, 7]] = original[[7, 5]]
            np.testing.assert_array_equal(stored @ x, full @ original)
            self.assertEqual((count, error), (2, 0))
            self.assertEqual(stored.dtype, np.dtype("<f2"))
        np.testing.assert_array_equal(full.ravel(), np.arange(24))

    def test_invalid_transforms(self):
        import numpy as np

        full = np.ones((1, 6))
        for idx, src in (
            ([0, 0], [0, 1]),
            ([4, 1], [0, 1]),
            ([1, 2], [1, 3]),
            ([0, 1], [0, 0]),
        ):
            with self.assertRaises(ValueError):
                c.fold(full, idx, src, False)
        full[0, 4] = np.nan
        with self.assertRaises(ValueError):
            c.fold(full, [0, 1], [0, 1], False)
