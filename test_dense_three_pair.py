import struct
import unittest
from unittest.mock import patch

import numpy as np

import dense_three_pair_report as r

z, w = r.z, r.w


class PairTests(unittest.TestCase):
    def test_offsets_are_exact(self):
        old, new = b"aabbccddee", b"1122334455"
        prefix = b"pre" + struct.pack("<ii", 5, 0)
        raw = prefix + old + b"post"
        self.assertEqual(w.edit(raw, old, new, "02", 2), prefix + b"11bb33ddeepost")
        self.assertEqual(w.edit(raw, old, new, "", 2), raw)
        for args in (
            (raw * 2, old, new, "02"),
            (raw, old, new, "20"),
            (raw, old, old, "2"),
            (raw, old, new, "00"),
            (raw[8:], old, new, "4"),
        ):
            self.assertRaises(ValueError, w.edit, *args, 2)

    def test_subsets(self):
        self.assertEqual(len(w.subsets()), 32)
        self.assertEqual(len(set(w.subsets())), 32)
        self.assertTrue(set(w.MASKS.values()) <= set(w.subsets()))
        self.assertEqual(w.MASKS[w.PAIR], w.MASKS[w.RULE] + w.MASKS[w.VALUE])
        self.assertEqual(len(w.MASKS[w.CONTROL]), 2)

    def test_scores(self):
        x = np.ones((4, 3, 5))
        y = x.copy()
        y[..., 2] = -2
        out = w.replay(x, y, x)
        self.assertEqual(set(out), set(w.subsets()))
        for key, (v, rmse) in out.items():
            self.assertEqual(v, [3 if "2" in key else 0] * 4)
            self.assertEqual(rmse, 0 if "2" in key else 3)
        y[0, 0, 0] = float("nan")
        self.assertRaises(ValueError, w.replay, x, y, x)

    def test_ranking_checks(self):
        d = {k: [[0] * 4, 0.0] for k in w.subsets()}
        for key in ("02", "024", "0234"):
            d[key] = [[45] * 4, 0.0]
        d["24"] = [[32] * 4, 0.0]
        w.validate(d)
        d["12"] = [[33] * 4, 0.0]
        self.assertRaises(ValueError, w.validate, d)
        del d["12"]
        self.assertRaises(ValueError, w.validate, d)

    def test_worlds(self):
        x = {("one", i, k) for i in range(8) for k in range(3)}
        vals = {w.PAIR: x, w.RULE: set(), w.BASE: x, w.VALUE: x}
        self.assertEqual(r.interaction(vals, ["one"], 50), (24, 24, 24))
        vals[w.BASE] = set()
        self.assertEqual(r.interaction(vals, ["one"], 50), (0, 0, 0))
        self.assertRaises(ValueError, r.interaction, vals, ["other"], 50)

    def test_panels(self):
        jobs = [j for p in z.PANELS for j in z.jobs(p)]
        self.assertEqual(len(jobs), 28)
        self.assertEqual(len({j.marker for j in jobs}), 28)
        for p in z.PANELS:
            initial = z.marker(p, w.BASE)
            self.assertNotEqual(initial, z.t.marker(z.t.BASE, p))
            self.assertIsNot(z.stage(p), z.t.stage(z.t.BASE, p))
            for j in z.jobs(p):
                self.assertIn(w.READY, j.requires)
                self.assertIn(z.t.marker(z.t.BASE, p), j.requires)
                self.assertIn(j.marker, set(r.milestones()))
                self.assertEqual(j.command[-3:-1], (z.SCRIPT.name, p))
            files = {z.marker(p, w.PAIR)}
            with patch("pathlib.Path.exists", lambda p, files=files: p in files):
                self.assertRaises(ValueError, r.available, p)
                files.add(initial)
                self.assertEqual(r.available(p), [w.BASE, w.PAIR])

    def test_geometry(self):
        # Exact completions and signed reversals have identical premise ordering
        # across both letter conventions and the word responses.
        qs = r.words.data.questions()[r.words.data.section(z.PANELS[0])]
        signal = [1.0 if q.answer in ("YES", "A") else -1.0 for q in qs]
        raw = [((2,), q.answer) for q in qs]
        hits, diag = r.geometry(qs, raw, signal)
        self.assertEqual(len(hits["all"]), 128)
        self.assertEqual(
            diag, (768, 0, 0, 1536, 768, 768, "2.0000", "0.0000", 1536, 768)
        )
        _, diag = r.geometry(qs, raw, [v + 2 for v in signal])
        self.assertEqual(diag[3:6], (768, 0, 768))
