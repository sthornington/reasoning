import unittest

import dense_input_report as inputs
import dense_route_start_report as s

z, v = s.z, s.v


class StartExchange(unittest.TestCase):
    def test_projection(self):
        def item(span, left, right):
            return {v.REST: [span], v.FIT: [left, right]}

        # On the line at x=0 and x=1. Pooling before projection would
        # incorrectly classify variation between histories as perpendicular.
        points = [item(1, 0, 1), item(4, 4, 0)]
        self.assertEqual(s.r.projection(points, v.FIT, 0, 1, True), (0.8, 0.8, 0, 0))
        self.assertEqual(
            s.r.projection([item(4, 2, 2)], v.FIT, 0, 1, False),
            (0.5, 0.25, 0.25, 0.5),
        )
        self.assertIsNone(s.r.projection(points[:1], v.FIT, 0, 1, True)[-1])
        for bad in (item(0, 1, 1), item(4, 0, 1)):
            with self.assertRaises(ValueError):
                s.r.projection([bad], v.FIT, 0, 1, True)

    def test_overlap(self):
        self.assertEqual(
            inputs.overlap({0, 1, 2}, {1, 2, 3}, {0, 1, 4}, {2, 3, 4}, {0, 1, 2, 3}),
            [1, 1, 1, 2, 2, 2],
        )
        self.assertEqual(inputs.transfer({}, {"logic": set()}), [])

    def sample(self):
        record = {k: [0.0] * 12 + [7] for k in v.ARMS}
        fit = record[v.FIT]
        fit[:8] = list(range(1, 9))
        fit[8:] = [4.0, 8.0, 9.0, 3.0, 4]
        record[v.REST][8:10] = [16.0, 32.0]
        fixed, only = (record[k] for k in v.ARMS[6:8])
        fixed[:8] = [0, 2, 3, 4, 0, 6, 7, 8]
        fixed[8:12] = [2, 1, 1, 3]
        only[:8] = [1, 0, 0, 0, 5, 0, 0, 0]
        return record

    def test_replay(self):
        for name in z.SAME:
            rec = self.sample()
            rec[name][-1] += 1
            with self.assertRaises(ValueError):
                z.cross(rec, self.sample())

    def test_intervention(self):
        for key in v.ARMS[6:8]:
            for index in range(8):
                rec = self.sample()
                rec[key][index] += 1
                with self.assertRaises(ValueError):
                    z.cross(rec, self.sample())

    def test_measurements(self):
        item = z.cross(self.sample(), self.sample())
        errors, fractions, changes = s.contrast([item], True)
        self.assertEqual(errors[v.FIT], [0.25, 0.25])
        self.assertEqual(fractions, [0.5, 0.125])
        self.assertEqual(changes, [1, 1, 0])
        self.assertEqual(s.contrast([item], False)[1], [1 / 9, 1])
        with self.assertRaises(ValueError):
            s.contrast([], True)
        item[v.FIT][8] = 0
        with self.assertRaises(ValueError):
            s.contrast([item], True)

    def test_source(self):
        self.assertIn("0,1,0,0,0,2,2,0,0", z.source())
        self.assertIn("std::copy_n(src.begin(),s.dim,x.begin());", z.source())
        self.assertEqual(v.ARMS[5:8], v.u.EDITS)
        self.assertEqual(s.r.CONTROLS, v.ARMS[6:8])
        self.assertEqual(s.r.CONTROLS, ("shuffle", "center"))

    def test_dependencies(self):
        build, narrow, wide = z.jobs()
        for task, w in zip((narrow, wide), (v.a.NARROW, v.a.WIDE), strict=True):
            self.assertEqual(task.marker, z.marker(w))
            self.assertIn(build.marker, task.requires)
            self.assertIn(v.marker(w, v.ARCHIVE), task.requires)
        with self.assertRaises(ValueError):
            z.marker("wrong")
