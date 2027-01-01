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

    def test_exact_rows_and_selector(self):
        import numpy as np

        import dense_three_request_fit as fit

        original = bytes(11280 + fit.parent.e.refit.e.BYTES)
        k, c = fit.sections(original)
        self.assertEqual(len(k), 4 * trace.W)
        saved = fit.splice(original, b"1" * len(k), b"2" * len(c))
        self.assertEqual(saved.count(b"1"), len(k))
        self.assertEqual(saved.count(b"2"), len(c))
        self.assertEqual(fit.splice(saved, k, c), original)
        with self.assertRaises(ValueError):
            fit.splice(original, k, c[:-4])
        x = np.zeros((12, 6, 3))
        y = np.arange(12) % 3
        x[np.arange(12), y, 2] = 1
        pred = fit.select(x, y, np.zeros(3))
        np.testing.assert_array_equal((x @ pred).argmax(1), y)
        with self.assertRaises(ValueError):
            fit.select(x, y + 1, np.zeros(3))

    def test_matches_and_standalone_jobs(self):
        import dense_three_request_report as r

        trial, fit = r.trial, r.fit
        test = data.questions(self.names, True)
        g = [
            v
            for k in (data.WEB, data.FACT)
            for triple in r.groups(test, k)
            for v in triple
        ]
        self.assertEqual(sorted(g), list(range(432)))
        gold = [q["gold"] for q in test]
        self.assertEqual(len(r.score(test, gold)), 432)
        gold[0] += " extra"
        self.assertEqual(len(r.score(test, gold)), 431)
        work = [
            fit.job(),
            data.teacher_job(),
            *(j for p in trial.PANELS for j in trial.jobs(p)),
        ]
        self.assertEqual(len(work), len({j.marker for j in work}))
        self.assertTrue(set(r.milestones()) <= {j.marker for j in work})
        self.assertTrue(all(data.REF not in j.requires for j in work))
        self.assertEqual(trial.fresh().vector(fit.RESET), fit.path(fit.BASE))
        self.assertNotEqual(
            trial.fresh().x.stage().binary(trial.t.MAIN), trace.cross.EXE
        )
        self.assertEqual(
            trial.marker(trial.DIRECT, fit.BASE),
            trial.previous.marker(trial.DIRECT, fit.BASE),
        )
