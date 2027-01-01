import struct
import unittest

import numpy as np

import dense_three_local_rule_report as r

m, f, p = r.m, r.f, r.pairs


class LocalRuleTests(unittest.TestCase):
    def test_fit(self):
        y = np.tile([-1, 1], 384)
        x = np.ones((768, 28))
        x[:, 5] = 0.375 + 0.02 * y
        w = f.fit.learn(x, y)
        self.assertEqual(len(w), 29)
        self.assertTrue(((x @ w[:-1] + w[-1]) * y > 0.99).all())
        with self.assertRaises(ValueError):
            f.fit.learn(x, np.ones(768))
        with self.assertRaises(ValueError):
            f.fit.axis({"user": "unrelated"})

    def test_placement(self):
        data = bytearray(901964)
        struct.pack_into("<i", data, f.f.POLICY, 26)
        data[f.START : f.START + 4 * f.D] = b"X" * (4 * f.D)
        rows = {
            a: struct.pack("<29f", *([k + 0.25] * 29))
            for k, a in enumerate(f.fit.OFFSETS)
        }
        files = f.install(bytes(data), rows)
        for a, v in files.items():
            self.assertEqual(len(v), 868288)
            self.assertNotIn(b"X", v)
            self.assertEqual(struct.unpack_from("<i", v, f.f.POLICY)[0], f.CODES[a])
        self.assertEqual(files[f.BOTH][-116:], files[f.SHIFT][-116:])
        self.assertEqual(struct.unpack("<29f", files[f.NEG][-116:]), (-0.25,) * 29)
        for k in f.KINDS:
            source = f.program(k)
            self.assertIn("decision[23]=float(z);", source)
            self.assertIn("timing>=33 && j==23", source)

    def test_thresholds(self):
        qs = [{} for _ in range(768)]
        for i in range(768):
            if i % 8 >= 6:
                low = i % 16 < 8
                qs[i] = {
                    "user": ("At least 4.1?" if low else "At least 3.9?")
                    + "\nsame card",
                    "system": "same",
                    "gold": ("NO" if low else "YES") + " 123 4.0",
                }
        pairs = p.opposite(qs)
        self.assertEqual(len(pairs), 96)
        self.assertEqual(p.paired({6, 7, 14}, pairs), {6})
        qs[14]["user"] += " x"
        with self.assertRaises(ValueError):
            p.opposite(qs)

    def test_controls(self):
        raw = {a: [([1, 2], "A")] for a in f.ORDER}
        outside = [[((1, 1, 1, 0), "passed")]]
        m.validate(raw, outside)
        raw[f.BOTH] = [([3, 2], "B")]
        with self.assertRaises(ValueError):
            m.validate(raw, outside)
        m.validate(raw, [[((1, 1, 1, 2), "passed")]])
        for c in f.f.CUTS:
            jobs = list(m.jobs(c))
            self.assertEqual(len(jobs), 17)
            self.assertEqual(jobs[6].marker, m.trial.marker(c))
            self.assertIn(m.old.sessions.engine.marker(c), jobs[7].requires)
            moved = list(p.moved.jobs(c))
            self.assertEqual(len(moved), 10)
            self.assertEqual(moved[-1].marker, p.moved.trial.marker(c))
            self.assertIn(p.moved.panels.REF, moved[0].requires)
            self.assertEqual(moved[0].command[-4], p.moved.SCRIPT.name)
            self.assertEqual(p.moved.trial.trial.inputs, p.moved.inputs)
            self.assertNotEqual(p.moved.trial.PANEL, p.moved.parent.trial.PANEL)
