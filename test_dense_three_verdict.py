import unittest

import dense_three_verdict_report as r
import dense_three_verdict_trace as t


def record(
    top=1398, req=r.YES, emitted=r.YES, slot=2, b=6, detect=0.8, high=32, delta=1
):
    return (
        top,
        req,
        emitted,
        slot,
        0,
        1,
        2,
        3,
        b,
        4,
        detect,
        0.5,
        delta,
        high,
        0,
        -0.5,
        0,
        0,
    )


class DecisionTests(unittest.TestCase):
    def test_choices(self):
        self.assertEqual(t.single(record(), 9), "passed")
        self.assertEqual(t.single(record(high=48, emitted=1398), 9), "logits")
        self.assertEqual(
            t.single(record(delta=-1, req=r.NO, emitted=r.NO), 9), "passed"
        )
        self.assertEqual(t.single(record(req=-1, emitted=1398, slot=-1), 9), "unset")
        self.assertEqual(
            t.single(record(req=-1, emitted=1398, detect=0.69), 9), "detector"
        )
        self.assertEqual(t.single(record(req=-1, emitted=1398, b=7), 9), "position")

    def test_invalid(self):
        for v in (
            record(high=48),
            record(delta=-1),
            record(b=7),
            record(b=9),
            record(req=-1, emitted=1398),
            record(high=float("nan")),
            record(detect=0.5),
        ):
            with self.assertRaises(ValueError):
                t.single(v, 9)

    def test_replay(self):
        payload = t.ROW.pack(*record()).ljust(t.stage.STRIDE, b"\0")
        p = [0] * 11
        self.assertEqual(t.verify_record(payload, p, [r.YES], -0.5)[0][1], "passed")
        for data, ids, signal in (
            (payload[:-1], [r.YES], -0.5),
            (payload[:-1] + b"1", [r.YES], -0.5),
            (payload, [r.NO], -0.5),
            (payload, [r.YES], 0.5),
        ):
            with self.assertRaises(ValueError):
                t.verify_record(data, p, ids, signal)

    def test_first_error(self):
        sample = {"gold": "YES abc 123", "seq": range(10)}
        rows = [
            (sample, ([1398], "B"), [(record(high=48, emitted=1398), "logits")]),
            (sample, ([r.YES, 1032, 2], "YES abc 123"), [(record(), "passed")]),
            (sample, ([r.YES, 1032, 2], "YES xyz 123"), [(record(), "passed")]),
            (sample, ([r.YES, 1032, 2], "YES abc 000"), [(record(), "passed")]),
        ]
        self.assertEqual(
            r.counts(rows),
            ([0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1], [4, 4, 4, 1, 3, 1, 0, 0]),
        )

    def test_observer(self):
        source = t.program(t.runner.LOGIC)
        self.assertIn("proposed=token;", source)
        self.assertEqual(source.count("best=bridge.choose(p,best);"), 1)
        self.assertEqual(t.ROW.size, 72)
        self.assertEqual(t.job(t.f.CUTS[0]).requires[0], t.build().marker)
