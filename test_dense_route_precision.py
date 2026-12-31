import unittest
from unittest.mock import Mock

import dense_route_precision as s
import dense_route_precision_report as report
import test_dense_route_path as prior

t = s.t
v = s.v


class Expansion(unittest.TestCase):
    def test_matched_metrics(self):
        raw, ref = prior.RoutePath().binary()
        path, best = t.unpack(raw, ref)
        new = {**best, v.JOINT: 8}
        meta = [("logic", 0, "direct", 8)]
        shifts = list(report.transitions(meta, [(path, best)], [(path, new)]))
        self.assertEqual(shifts[0][4:], (1, 0, 1, 1, 0))
        same = list(report.contrast(meta, [(path, best)], [(path, new)]))
        self.assertEqual([m[2] for m in same], list(report.SITES))
        self.assertTrue(all(m[5] == 1.0 for m in same))

    def test_exact_start(self):
        raw, ref = prior.RoutePath().binary()
        self.assertEqual(s.header(raw, ref), ref)
        ref[v.FIT][8] = 1
        self.assertNotEqual(s.header(raw, ref), ref)
        ref[v.FIT][0] = 1
        with self.assertRaises(ValueError):
            s.header(raw, ref)
        with self.assertRaises(ValueError):
            s.header(raw[:-3], ref)

    def test_rollback(self):
        raw, ref = prior.RoutePath().binary()
        self.assertEqual(s.header(raw, ref), ref)
        damaged = bytearray(raw)
        damaged[t.HEADER - 1] = 0x7F
        with self.assertRaises(ValueError):
            s.header(bytes(damaged), ref)

    def test_scope(self):
        self.assertEqual(len(s.e.SITES), 42)
        self.assertNotIn("blk.2.ffn_down.weight", s.e.SITES)
        self.assertIn("blk.8.attn_k.weight", s.e.SITES)
        self.assertNotIn("blk.3.ffn_norm.weight", s.e.SITES)
        with self.assertRaises(ValueError):
            s.e.directory(Mock(data=b"", data_offset=0, tensors=[]), 0)

    def test_prerequisites(self):
        jobs = list(s.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 4)
        for i, w in enumerate((v.a.NARROW, v.a.WIDE)):
            dep, job = jobs[2 * i : 2 * i + 2]
            self.assertEqual(dep.marker, s.e.marker(w))
            self.assertIn(dep.marker, job.requires)
            self.assertIn(t.marker(w, v.OTHER), job.requires)
            self.assertNotEqual(job.marker, t.marker(w, v.OTHER))
