import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_joint_report as bridge
import dense_route_path_report as r

p = r.t
v = p.v


class RoutePath(unittest.TestCase):
    def test_teacher_overlaps(self):
        before, after, teacher = {1, 2, 3, 4}, {1, 2, 5, 7}, {1, 2, 3, 5, 6}
        self.assertEqual(bridge.retained(before, after, teacher), [3, 3, 2, 1, 1, 1])
        j = bridge.j
        data = {(j.WIDE, j.JOINT): {"logic": before}}
        self.assertEqual(bridge.segment_rows(data, {"logic": teacher}), [])
        data[j.WIDE, j.EARLY] = {"logic": after}
        self.assertIn(
            "| parent | early | logic | 3 | 3 | 2 | 1 | 1 | 1 |",
            bridge.segment_rows(data, {"logic": teacher}),
        )

    def binary(self):
        positions = {
            v.JOINT: 0.0,
            v.BACK: 0.0,
            v.SEARCH: 1.0,
            v.ALL: 1.0,
            v.REST: 1.0,
            v.LAST: 1.0,
            v.FIT: 0.25,
            v.a.CENTER: 0.5,
            v.a.SHUFFLE: 0.75,
            p.WEAK: 1 / 64,
            p.REVERSE: -0.25,
        }
        data = {}
        distances = []
        for m in p.NAMES:
            x = positions[m]
            left, right = x * x, (x - 1) ** 2
            a = [left] * 4
            b = [right] * 4
            if m in (v.REST, v.LAST):
                a[0], b[0] = 0.0, 1.0
            data[m] = a + b + [left, left, right, right, 7 if m != v.FIT else 8]
            distances.extend([left, right])

        def header(names):
            return b"".join(v.PRE.pack(*data[k][:8]) for k in names) + b"".join(
                v.POST.pack(*data[k][8:]) for k in names
            )

        return (
            header(p.NAMES) + p.STEP.pack(*distances) * len(p.POINTS),
            v.unpack(header(v.ARMS)),
        )

    def test_roundtrip(self):
        raw, ref = self.binary()
        path, best = p.unpack(raw, ref)
        self.assertEqual(len(path), 49)
        self.assertEqual(best[v.FIT], 8)
        self.assertEqual(path[0][v.JOINT], (0.0, 1.0))
        self.assertEqual(p.FINAL[:4], ("F2", "A3", "F3", "A4"))
        self.assertEqual(p.FINAL[-4:], ("A25", "F25", "norm", "scores"))
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "measure"
            file.write_bytes(raw * 2)
            self.assertEqual(p.decode(file, [ref]), [(path, best)])
            file.write_bytes(raw * 2 + b"x")
            with self.assertRaises(ValueError):
                p.decode(file, [ref])
            file.write_bytes(raw * 2)
            with file.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"z")
            with self.assertRaises(ValueError):
                p.decode(file, [ref])

    def test_reject_tampering(self):
        raw, ref = self.binary()
        for part in (
            raw[:-1],
            raw[: p.HEADER] + bytes(p.STEP.size) + raw[p.HEADER + p.STEP.size :],
        ):
            with self.assertRaises(ValueError):
                p.unpack(part, ref)
        ref[v.FIT][-1] = 3
        with self.assertRaises(ValueError):
            p.unpack(raw, ref)

    def test_scale(self):
        raw, ref = self.binary()
        i = p.NAMES.index(p.WEAK) * v.PRE.size
        with self.assertRaises(ValueError):
            p.unpack(raw[:i] + v.PRE.pack(*([1.0] * 8)) + raw[i + v.PRE.size :], ref)

    def test_events(self):
        a = [False] * len(p.POINTS)
        a[0:2] = [True] * 2
        self.assertEqual(r.sustained(a), "—")
        a[3:6] = [True] * 3
        self.assertEqual(r.sustained(a), "A4")
        a[2] = True
        self.assertEqual(r.sustained(a), "F2")
        with self.assertRaises(ValueError):
            r.sustained(a[:-1])

    def test_target_and_choices(self):
        z = p.unpack(*self.binary())
        items = list(
            r.metrics([("logic", 9, "direct", 8), ("cards", 1, "direct", 7)], [z, z])
        )
        self.assertEqual(items[0][3], ("no", "—", "—", "—"))
        self.assertEqual(items[0][4][0][5:7], (1 / 256, 1))
        self.assertEqual(items[1][3], ("yes", "F2", "F2", "—"))
        self.assertEqual(items[1][4][0][0], 9 / 16)
        self.assertEqual(items[0][5][v.FIT], (1, 1, 0, 1))
        self.assertEqual(items[1][5][v.FIT], (0, 0, 1, 1))
        with self.assertRaises(ValueError):
            r.first([(2, 7, *z), (2, 7, *z)])
        with self.assertRaises(ValueError):
            r.values([], True)

    def test_layout(self):
        self.assertIn("Weak, Reverse, Reset", p.source())
        self.assertEqual(p.NAMES[5:8], v.u.EDITS)
        jobs = list(p.jobs())
        self.assertEqual(len({k.marker for k in jobs}), 5)
        for job in jobs[1:]:
            self.assertIn(jobs[0].marker, job.requires)
            self.assertIn(v.marker(*job.command[-2:]), job.requires)
