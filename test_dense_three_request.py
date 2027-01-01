"""Separate matched request families and keep partial outputs on development data."""

from unittest import TestCase
from unittest.mock import patch

import dense_three_request_trace as trace

data = trace.data


class RequestTests(TestCase):
    def setUp(self):
        self.names = [
            [str(i) + "X" + s for s in ("", "a", "ab")]
            for i in range(data.TRAIN + data.TEST)
        ]

    def test_split_and_rosters(self):
        train, test = [data.questions(self.names, held) for held in (False, True)]
        self.assertEqual([len(train), len(test)], [864, 432])
        self.assertTrue({q["user"] for q in train}.isdisjoint(q["user"] for q in test))
        with self.assertRaises(ValueError):
            data.questions(self.names[:-1], True)
        for base in range(0, len(test), 18):
            block = test[base : base + 18]
            for row in range(3):
                a = block[row * 3 : row * 3 + 3]
                self.assertEqual(len({q["user"].split("\n", 1)[1] for q in a}), 1)
                self.assertEqual(
                    [q["gold"] for q in a], ["WEB " + m for m in a[0]["dates"]]
                )
                b = block[9 + row :: 3]
                self.assertEqual(len({q["user"].split("\n", 1)[1] for q in b}), 1)
                self.assertEqual(
                    [q["gold"] for q in b],
                    ["FACT " + s for s in self.names[data.TRAIN + b[0]["subject"]]],
                )

    def test_no_reference_contamination(self):
        dev = data.questions(self.names, False)
        rows = [([i + 100], [*range(11, 21), 2], [5, 15, 25]) for i in range(len(dev))]
        with patch.object(
            data, "checked", return_value={"names": self.names, "train": rows}
        ):
            out = trace.records.__wrapped__()
        self.assertEqual(len(out), 1296)
        for seq, label, width, step in out:
            self.assertNotIn(2, seq[4:])
            if seq[0]:
                self.assertEqual(seq[5:], list(range(11, 20)))
                self.assertEqual(label, dev[seq[4] - 100]["index"])
            else:
                self.assertEqual(seq[5:], list(range(11, 13 + step)))
                self.assertEqual(
                    label, 22 if step == width else (14 if step == 1 else 18)
                )

    def test_output_shape_and_references(self):
        self.assertIn("constexpr int dims[6]={4,14,18,22,6,24}", trace.program())
        self.assertEqual(trace.STRIDE, 4 * (8448 * 2 + 6))
        jobs = [*trace.jobs(), data.teacher_job()]
        self.assertEqual(len({j.marker for j in jobs}), 4)
        self.assertEqual(jobs[-1].marker, data.REF)
        self.assertNotIn(data.REF, jobs[-2].requires)
