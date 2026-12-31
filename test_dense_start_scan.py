"""Projector-aware ranking and prospective replication controls."""

import unittest
from importlib.util import find_spec

import dense_start_repeat as r


@unittest.skipUnless(find_spec("numpy"), "Study image supplies NumPy")
class Ranking(unittest.TestCase):
    def test_weighted_tie_and_heldout(self):
        import numpy as np

        rows = np.array([[3, 3, 2], [3, 3, 2], [0, 1, 4]])
        d = r.scan.measure(rows, np.array([[1, 0, 2]]), np.array([1, 2, 3]), split=2)
        self.assertEqual(
            [d[x] for x in ("raw", "ties", "index", "winner")], [0, 2, 1, 2]
        )
        self.assertAlmostEqual(d["train"], 18 / 39)
        self.assertAlmostEqual(d["check"], 2 / 50)
        self.assertEqual(d["later"], 0)

    def test_reject_unusable_norms(self):
        import numpy as np

        for vector in ([0, 0], [0, -1], [1, np.nan]):
            with self.assertRaises(ValueError):
                r.scan.shares(np.ones((1, 2)), np.array(vector))


class Replication(unittest.TestCase):
    def test_selection(self):
        stats = [{"index": 0, "winner": 0, "check": 0.5} for _ in range(25)]
        origin = [[0] for _ in stats]
        origin[10] = [7, 8, 6, 4, 3]
        for i in (2, 10, 17):
            j = 3 if i == 10 else 0
            stats[i].update(index=j, winner=j, check=0.51)
        r.verify(stats, origin)
        stats[1]["check"] = 0.99
        with self.assertRaises(ValueError):
            r.verify(stats, origin)
        stats[1]["check"] = 0.5
        origin[10].reverse()
        with self.assertRaises(ValueError):
            r.verify(stats, origin)

    def test_prespecified_controls(self):
        work = list(r.jobs())
        self.assertEqual(len(work), 33)
        future = {j.marker for j in work}
        for j in work:
            self.assertTrue(future.isdisjoint(j.requires))
            future.remove(j.marker)
        lookup = {j.marker: j.requires for j in work}
        for i in r.TARGETS:
            rows = r.rows(i)
            self.assertEqual(len(rows["spare"]), 255)
            self.assertEqual(
                set(rows["spare"]) ^ set(rows["spare2"]), {r.TARGETS[i][0], 2}
            )
            for panel in r.t.PANELS:
                for arm in rows:
                    item = r.marker(i, arm, panel)
                    self.assertIn(r.scan.DONE, lookup[item])
                    if arm != r.RESET:
                        self.assertIn(item, lookup[r.marker(i, r.RESET, panel)])
