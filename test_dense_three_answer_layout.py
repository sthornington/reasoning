import struct
import unittest

import numpy as np

import dense_three_answer_layout_report as report

s = report.study


class CommandLayoutTests(unittest.TestCase):
    def test_shared_space_matches_direct_ridge(self):
        f = s.old
        raw = bytearray(f.LENGTH + 8 + 9 * 4 * f.source.W)
        struct.pack_into("<iff", raw, 11280, 4, 0.35, 48)
        parent = raw.copy()
        rng = np.random.default_rng(4813)
        x = rng.standard_normal((14, 7))
        y = np.eye(3)[np.arange(len(x)) % 3]
        split = f.source.projection(x, y, 0.001)
        pooled = f.source.projection(x, y.sum(axis=1), 0.001)
        for i, col in zip((6, 14, 18), split.T, strict=True):
            struct.pack_into("<7f", raw, s.span_row(i).start, *col)
            struct.pack_into("<f", parent, s.span_row(i).start, 0.5)
        edits = s.install(raw, parent)
        self.assertEqual(edits[s.FLAG][11280], 3)
        self.assertEqual(edits[s.FLAG][11281:], raw[11281:])
        for a in (s.MERGE, s.BOTH):
            data = edits[a]
            self.assertEqual(len(data), len(raw))
            np.testing.assert_allclose(
                struct.unpack_from("<7f", data, s.span_row(6).start), pooled, atol=2e-6
            )
            back = bytearray(data)
            for k in (6, 14, 18):
                back[s.span_row(k)] = raw[s.span_row(k)]
            self.assertEqual(raw, back)
        for k in s.NAMES:
            self.assertEqual(edits[s.MERGE][s.span_row(k)], bytes(f.WIDTH))
            self.assertEqual(edits[s.BOTH][s.span_row(k)], parent[s.span_row(k)])
        with self.assertRaises(ValueError):
            s.install(edits[s.FLAG], parent)

    def test_labels_and_history_isolation(self):
        for k in (1, 5):
            self.assertIn(s.old.source.slot("YES", k, "argument"), s.NAMES)
            self.assertEqual(s.span.slot("YES", k, "argument"), 6)
        for k, slot in ((3, 14), (4, 18)):
            self.assertEqual(s.span.slot("FACT", k, "body"), slot)
        self.assertIn("step==1 || step==5", s.correct.native.program())
        self.assertNotIn("step==1 || step==5", s.prior.native.program())
        self.assertNotEqual(s.correct.native.BUILD, s.prior.native.BUILD)
        self.assertEqual(len(set(report.milestones())), 10)
        for c in s.old.cap.CUTS:
            jobs = list(s.jobs(c))
            self.assertEqual(len(jobs), 10)
            self.assertIn(s.prior.marker(c), jobs[1].requires)
            self.assertIn(s.correct.marker(c), jobs[2].requires)
            self.assertNotEqual(s.sessions.engine.marker(c), s.trial.engine.marker(c))
            self.assertEqual(s.head(c, s.RESET), s.old.head(c, s.old.BOTH))
