"""Independent contrasts and checks for the positional weight ablations."""

import math
import struct
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import dense_layer_two as s
import dense_origin as o
import dense_paired_trial as p


class Localization(unittest.TestCase):
    def test_distinct_replicate(self):
        rows = list(o.pairs())
        old = {x[0] for *_, pair in o.d.pairs() for x in pair}
        fresh = {x[0] for *_, pair in rows for x in pair}
        self.assertEqual(len(fresh), 576)
        self.assertFalse(fresh & old)
        self.assertEqual([sum(k == a for k, *_ in rows) for a in o.SEEDS], [96] * 3)
        with patch.object(o, "SEEDS", o.d.SEEDS), self.assertRaises(ValueError):
            list(o.pairs())

    def test_gate_row_checks(self):
        with patch.object(o.n, "STRIDE", 16):
            original = struct.pack("<4f", 1, 2, 3, 4)
            good = struct.pack("<4f", 0, 2, -0.0, 4)
            o.verify_row(original, good, [0, 2])
            o.verify_row(original, original, [])
            for bad in (
                good[:-4],
                original,
                struct.pack("<4f", 0, 3, 0, 4),
                struct.pack("<4f", math.nan, 2, 0, 4),
            ):
                with self.assertRaises(ValueError):
                    o.verify_row(original, bad, [0, 2])
            with self.assertRaises(ValueError):
                o.verify_row(original, good, [])

    def test_capture_format_and_position_boundaries(self):
        self.assertIn("pos+1==length_now", s.code())
        self.assertIn("row*1320,1320", o.code())
        self.assertNotIn("expected.data()+row*bytes", o.code())
        self.assertEqual(s.TESTS["first"], (0, 2))
        self.assertEqual(o.CASES["together"], ((0, 8352), -1))
        n = s.n.WIDTH
        raw = s.NORM.pack(*range(4 * n))
        self.assertEqual(s.energies(raw)[2][2], 2 * n + 2)
        with self.assertRaises(ValueError):
            s.energies(struct.pack("<d", math.inf) + raw[8:])

    def test_dependencies(self):
        work = list(s.jobs()) + list(o.jobs()) + list(p.v.jobs())
        for panel in p.t.PANELS:
            work.extend(p.jobs(panel))
        later = {j.marker for j in work}
        self.assertEqual(len(later), len(work))
        for item in work:
            self.assertTrue(later.isdisjoint(item.requires))
            later.remove(item.marker)
        self.assertTrue(
            {o.marker(k) for k in o.CASES if k != o.RESET}
            <= set(list(o.jobs())[-1].requires)
        )


@unittest.skipUnless(find_spec("numpy"), "Study image supplies NumPy")
class Pairing(unittest.TestCase):
    def test_controls(self):
        import numpy as np

        items = list(p.t.b.cases.cases())[:160]
        gold = np.array([1 if q["gold"] == "YES" else -1 for q in items])
        gaps = gold + 9
        scores, errors = p.v.targets(items, gaps, gold)
        self.assertEqual(errors[p.v.PAIR], 0)
        self.assertGreater(errors[p.v.SINGLE], 0)
        self.assertEqual(errors[p.v.MISMATCH], 128)
        for key, values in scores.items():
            self.assertAlmostEqual(float(np.mean(values**2)), 9)
            if key != p.v.RAW:
                self.assertTrue(np.all(values * gold > 0))
        np.testing.assert_array_equal(scores[p.v.PAIR], 3 * gold)
        opposite, _ = p.v.targets(items, -gaps, gold)
        np.testing.assert_array_equal(opposite[p.v.RAW], -3 * gold)
        np.testing.assert_array_equal(opposite[p.v.PAIR], 3 * gold)
        for corrupt in [items[:1], items[:2], items * 2]:
            with self.assertRaises(ValueError):
                p.v.targets(corrupt, [1] * len(corrupt), [1] * len(corrupt))

    def test_order_independence(self):
        import numpy as np

        items = list(p.t.b.cases.cases())[:160]
        gold = [1 if q["gold"] == "YES" else -1 for q in items]
        gaps = np.random.default_rng(135).normal(size=160)
        scores, errors = p.v.targets(items, gaps, gold)
        reverse, other = p.v.targets(items[::-1], gaps[::-1], gold[::-1])
        self.assertEqual(errors, other)
        for key, values in scores.items():
            np.testing.assert_allclose(values, reverse[key][::-1])


class Start(unittest.TestCase):
    def test_state_integrity(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import dense_start as st

        with TemporaryDirectory() as directory:
            path = Path(directory) / "start.bin"
            data = struct.pack("<f", 1.0) * (st.BYTES // 4)
            path.write_bytes(data)
            self.assertEqual(len(st.check_state(path)), 64)
            for bad in (
                data[:-4],
                bytes(len(data)),
                struct.pack("<f", math.nan) + data[4:],
            ):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    st.check_state(path)

    def test_state_provenance(self):
        import dense_start as st

        k = st.SMALL[0]
        self.assertEqual(st.mode(k, st.PLAIN), (0, None))
        self.assertEqual(st.mode(k, st.OWN), (1, k))
        self.assertEqual(st.mode(k, st.DONOR), (1, st.WIDE))
        self.assertEqual(st.mode(k, st.LAYER), (2, st.WIDE))
        self.assertEqual(st.mode(k, st.RESTORE), (0, None))
        self.assertIn("runner.add(0,0,1,true)", st.source())
        self.assertEqual(st.source().count("start.begin(int(p.size()))"), 1)
        work = list(st.jobs())
        self.assertEqual(len(work), 20)
        later = {job.marker for job in work}
        for job in work:
            self.assertTrue(later.isdisjoint(job.requires))
            later.remove(job.marker)
