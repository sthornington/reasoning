import struct
import unittest

import dense_three_verdict_trial as m
import dense_three_verdict_write_report as r
from test_dense_three_verdict import record

f = m.fit


class WriteTests(unittest.TestCase):
    def test_files(self):
        p = f.f.POLICY
        v = bytearray(924012)
        with self.assertRaises(ValueError):
            f.install(bytes(v))
        struct.pack_into("<i", v, p, 13)
        out = f.install(bytes(v))
        self.assertEqual(set(out), set(f.EDITS))
        for k, b in out.items():
            self.assertEqual(struct.unpack_from("<i", b, p)[0], f.CODES[k])
            self.assertEqual(b[:p] + b[p + 4 :], v[:p] + v[p + 4 :])

    def test_gate(self):
        ref = ([1398, 2], "B")
        correct = ([r.trace.YES, 2], "YES")
        raw = {k: [ref] for k in f.ORDER}
        trace = [[(record(high=49, emitted=1398), "logits")]]
        with self.assertRaisesRegex(ValueError, "Forced"):
            m.validate(raw, trace)
        raw[f.FORCE] = [correct]
        m.validate(raw, trace)
        with self.assertRaisesRegex(ValueError, "outside"):
            m.validate(raw, [[(record(slot=1, emitted=1398), "logits")]])
        raw[f.BOTH] = [([r.trace.YES, 2], "other")]
        with self.assertRaisesRegex(ValueError, "later tokens"):
            m.validate(raw, trace)

    def test_scores(self):
        qs = [{"gold": "YES abc 456"}, {"gold": "NO abc 456"}]
        ref = [([1398, 2], "B"), ([r.trace.NO, 2], qs[1]["gold"])]
        after = [([r.trace.YES, 2], qs[0]["gold"]), ([r.trace.NO, 2], "NO abc 123")]
        rows = r.score(qs, {0}, {f.BASE: ref, f.LETTER: after})
        self.assertEqual(
            rows[1], "| All | letters-off | 2 | 0 | 2 | 1 | 0 | 1 | 1 | 1 |"
        )
        self.assertEqual(
            rows[-1], "| Teacher | letters-off | 1 | 0 | 1 | 1 | 0 | 1 | 1 | 0 |"
        )

    def test_constant_opening(self):
        qs = [{"gold": "YES a 123"}, {"gold": "NO b 456"}]
        records = [([r.trace.NO, 2], "NO b 456")] * 2
        rows = r.by_sign(qs, {0}, {f.BASE: records})
        self.assertEqual(rows[0], "| All | YES | joint | 1 | 0 | 1 | 0 | 0 | 0 |")
        self.assertEqual(rows[1], "| All | NO | joint | 1 | 0 | 1 | 0 | 1 | 1 |")
        self.assertEqual(rows[3], "| Teacher | NO | joint | 0 | 0 | 0 | 0 | 0 | 0 |")

    def test_runners(self):
        for kind in f.KINDS:
            src = f.program(kind)
            self.assertIn("b.initial && b.slot==2 && b.decision[24]>=0.7f", src)
            self.assertIn("timing==24 && initial && slot==2", src)
            self.assertLess(
                src.index("const double scale=std::sqrt(ss/width)"),
                src.index("r=original;"),
            )
        for c in f.f.CUTS:
            jobs = list(m.jobs(c))
            self.assertEqual(len(jobs), 17)
            self.assertIn(f.marker(c), jobs[0].requires)
            self.assertEqual(jobs[6].marker, m.trial.marker(c))
            self.assertEqual(jobs[13].marker, m.sessions.engine.marker(c))
            self.assertIn(m.old.sessions.engine.marker(c), jobs[7].requires)
            self.assertIn(m.trial.marker(c), set(r.milestones()))
