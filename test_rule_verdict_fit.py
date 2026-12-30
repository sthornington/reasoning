from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import rule_verdict_fit as f
import rule_verdict_search as search

v = f.v


class Readout(TestCase):
    def test_dual_ridge_and_cap(self):
        delta, penalty, div = f.ridge([[1, 0], [0, 1]], [0.02, -0.03])
        self.assertAlmostEqual(penalty, 0.01)
        self.assertEqual(div, 1.0)
        self.assertAlmostEqual(delta[0], 0.02 / 1.01)
        self.assertAlmostEqual(delta[1], -0.03 / 1.01)
        delta, _, div = f.ridge([[1, 0], [1, 0]], [1.0, 1.0])
        self.assertGreater(div, 1)
        self.assertAlmostEqual(delta[0], 0.1)
        self.assertRaises(ValueError, f.ridge, [[0, 0]], [0.0])

    def test_physical_export_verifies_every_other_byte(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "parent"
            dst = Path(tmp) / "child"
            src.write_bytes(b"firstoldlast")
            f.export(src, dst, 5, b"old", b"new")
            self.assertEqual(src.read_bytes(), b"firstoldlast")
            self.assertEqual(dst.read_bytes(), b"firstnewlast")
            for raw in (b"firstbadlast", b"firstnewlost", b"FIrstnewlast"):
                dst.write_bytes(raw)
                self.assertRaises(
                    ValueError, f.compare_files, src, dst, 5, b"old", b"new"
                )
            self.assertRaises(ValueError, f.export, src, src, 5, b"old", b"new")

    def test_opposites_and_competing_token(self):
        rows = [
            (s, k, [], y)
            for s in v.SPLITS
            for k in v.CONTEXTS
            for _ in range(6)
            for y in (v.NO, v.YES)
        ]
        stats = [(3.0, 1.0, 7.0, 0.0), (5.0, 1.0, 7.0, 0.0)] * 72
        target = f.ideal(stats)
        self.assertEqual(target[24:48], stats[24:48])
        for seq, field in ((stats, "yes"), (target, "right")):
            summary = f.summarize(rows, seq)["check"]["reading"]
            self.assertEqual(summary[field], list(range(6)))
            self.assertEqual(summary["ordered"], list(range(6)))
        target[0] = (0, 0, 7, 1)
        self.assertEqual(f.summarize(rows, target)["select"]["reading"]["other"], [0])
        self.assertRaises(ValueError, f.verify, stats, target)
        self.assertRaises(ValueError, f.winner, (1.0, 2.0, v.YES, 1.0))
        self.assertRaises(ValueError, f.ideal, stats[:-1])

    def test_retrospective_cpu_disagreements_remain(self):
        data = [
            {"gold": gold, "original": v.YES, "group": "yes"}
            for gold in ("YES", "NO") * 2
        ]
        scores = {
            "parent": [[4, 0, 5, -1], [2, 0, 5, -1], [4, 0, 5, -1], [0, 1, 5, -1]]
        }
        results = search.summarize(data, scores)
        self.assertIn(("yes", 2, 1, "parent", 2, 1, 0, 0, 0), results)
        self.assertIn(("yes", 2, 1, "ideal", 2, 2, 0, 1, 0), results)
        self.assertRaises(ValueError, search.centered, scores["parent"][:-1])
        self.assertRaises(ValueError, search.summarize, data[:-1], scores)
