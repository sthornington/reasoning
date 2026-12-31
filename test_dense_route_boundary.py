import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_route_boundary_report as r

v = r.v


class Boundary(unittest.TestCase):
    def binary(self, fault=None, value=4.0):
        # Only the scalar layout is under test here.
        records = []
        x = [0.0] * 4
        d = [3.0, 4.0, 5.0, 6.0]
        z = [0.0, 4.0, 5.0, 6.0]
        t = [3.0, 0.0, 0.0, 0.0]
        for arm in v.ARMS:
            first, last = (x, d)
            if arm in (v.ALL, v.SEARCH):
                first, last = d, x
            elif arm in (v.REST, v.LAST):
                first, last = z, t
            elif arm in v.a.EDITS:
                first, last = t, z
            rec = first + last + [0.0, 0.0, 2.0, 3.0, 1]
            if arm == v.REST:
                rec[8:] = [2.0, 3.0, 0.0, 0.0, 2]
            if arm == fault:
                rec[8] = value
            records.append(rec)
        return b"".join(v.PRE.pack(*z[:8]) for z in records) + b"".join(
            v.POST.pack(*z[8:]) for z in records
        )

    def test_memory_and_corruption(self):
        data = v.unpack(self.binary())
        self.assertEqual(data[v.JOINT], data[v.BACK])
        for bad in (
            self.binary(v.ALL),
            self.binary(v.REST),
            self.binary(v.BACK),
            self.binary(v.FIT, float("nan")),
            self.binary()[:-1],
        ):
            with self.assertRaises(ValueError):
                v.unpack(bad)

    def test_duplicate(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "block"
            path.write_bytes(self.binary() * 3)
            self.assertEqual(len(v.decode(path, 2)), 2)
            path.write_bytes(self.binary() * 2 + self.binary(v.FIT))
            with self.assertRaises(ValueError):
                v.decode(path, 2)
            with self.assertRaises(ValueError):
                v.decode(path, 1)

    def test_matched(self):
        ids = list(v.indices())
        self.assertEqual(len(set(ids)), 240)
        self.assertEqual(sum(i < v.x.LOGIC for i in ids), 96)
        self.assertEqual(
            [sum((i - 384) // 3 % 8 == k for i in ids[96:]) for k in range(8)], [18] * 8
        )
        for i in ids:
            size = 8 if i < 384 else 3
            j = i // size
            self.assertTrue(set(range(size * j, size * (j + 1))) <= set(ids))
        a, b = v.paired([1, 10, 34])
        self.assertEqual(v.paired(b), (a, b))
        self.assertEqual(a, b[:-3])
        with self.assertRaises(ValueError):
            v.paired([1, 2, 3])

    def test_comparisons(self):
        item = v.unpack(self.binary())
        other = v.unpack(self.binary())
        other[v.FIT][3] = 10
        pair = r.contrast([(2, 1, item)], [(2, 1, other)])
        self.assertEqual(r.transitions(pair, 3, 7), [0, 1, 0, 0, 0])
        self.assertAlmostEqual(r.ratio([item], v.FIT, 3, 7, True), 0.0)
        self.assertAlmostEqual(r.ratio([item], v.FIT, 3, 7, False), 1.0)
        with self.assertRaises(ValueError):
            r.contrast([(1, 1, item)], [(2, 1, other)])
        with self.assertRaises(ValueError):
            r.paired([(2, 1, item), (2, 1, other)])
        with self.assertRaises(ValueError):
            r.decisions([(1, -1, item)])

    def test_gains_and_losses(self):
        z = v.unpack(self.binary())
        hits = r.decisions([(1, 1, z), (2, 2, z)])
        self.assertEqual(hits[v.REST], [1, 1, 1, 2])
        self.assertEqual(hits[v.JOINT], [1, 0, 0, 0])
        self.assertFalse(r.stats([z], True)[2])

    def test_schedule(self):
        tasks = list(v.jobs())
        self.assertEqual(len({t.marker for t in tasks}), 6)
        self.assertIn(tasks[2].marker, tasks[4].requires)
        self.assertIn(tasks[3].marker, tasks[5].requires)
        self.assertNotEqual(
            v.marker(v.a.WIDE, v.ARCHIVE), v.marker(v.a.NARROW, v.ARCHIVE)
        )
