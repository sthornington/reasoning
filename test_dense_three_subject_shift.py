import unittest

import numpy as np

import dense_three_subject_report as report

s = report.shift
p = s.panel
f = s.f


class FieldOrderTests(unittest.TestCase):
    def test_same_evidence_and_answer(self):
        q = {
            "user": "Question\nA sensor. Sample month 2011-07. Catalog card 258.\nReading.\nB sensor. Sample month 2019-02. Catalog card 101.\nFinish",
            "gold": "WEB 2011-07",
        }
        x = p.swap(q)
        self.assertEqual(x["gold"], q["gold"])
        self.assertEqual(sorted(q["user"].split()), sorted(x["user"].split()))
        self.assertIn("A sensor. Catalog card 258. Sample month 2011-07.", x["user"])
        with self.assertRaises(ValueError):
            p.swap(x)
        p.paired([1, 1, 2], [2, 1, 1])
        for y in ([1, 1, 2], [1, 2], [1, 2, 2]):
            with self.assertRaises(ValueError):
                p.paired([1, 1, 2], y)

    def test_labels_follow_counterpart(self):
        dates = [1, 2, 3, 4, 5, 6, 7]
        old = [
            [90] + dates + [30, 31] + (dates if i & 2 else dates[:-1] + [8])
            for i in range(8)
        ]
        new = [[90, 30, 31] + dates + x[10:] for x in old]
        truth = np.array([-1] * 4 + [1] * 4)
        result = s.changed_targets(old, new, truth)
        self.assertEqual(result.tolist(), [-1] * 4 + [3] * 4)
        with self.assertRaises(ValueError):
            s.changed_targets(old, old, truth)
        new[4][-1] = 7
        with self.assertRaises(ValueError):
            s.changed_targets(old, new, truth)

    def test_counts_are_paired(self):
        a = np.tile([-1] * 4 + [7] * 4, 96)
        b = np.tile([-1] * 4 + [13] * 4, 96)
        hit = np.tile([0] * 4 + [7, 7, 7, 8], 96)
        moved = np.tile([0] * 4 + [13, 7, 9, 13], 96)
        counts = s.comparisons(a, b, hit, moved)
        self.assertEqual(counts, [[144, 96, 48, 48, 96, 48, 48, 48]] * 2)
        report_rows = report.field_order({k: counts for k in s.ARMS})
        self.assertIn(
            "| joint | Initial | 144 | 96 | 48 | 48 | 96 | 48 | 48 | 48 |", report_rows
        )
        with self.assertRaises(ValueError):
            s.comparisons(a, a, hit, moved)

    def test_frozen_transfer(self):
        t = report.month
        self.assertIs(report.crossed.replicate, t)
        self.assertIs(report.crossed.f, f)
        self.assertEqual(report.prior.f.ORDER[0], "residual")
        self.assertEqual(t.study.ORDER, f.ORDER)
        self.assertEqual(t.previous.study.ORDER[0], "residual")
        for c in f.CUTS:
            record, assess = s.jobs(c)
            self.assertIn(record.marker, assess.requires)
            self.assertIn(p.READY, record.requires)
            self.assertEqual(assess.marker, s.marker(c))
            jobs = list(t.jobs(c))
            self.assertEqual(len(jobs), len(f.ORDER))
            self.assertEqual(t.marker(c), jobs[-1].marker)
            self.assertIn(t.previous.marker(c), jobs[0].requires)
            self.assertIn(report.m.trial.marker(c), jobs[0].requires)
            for a, j in zip(f.ORDER, jobs, strict=True):
                self.assertEqual(t.study.stage(c).gain.head(a), f.head(c, a))
                self.assertEqual(j.command[-3:], (t.SCRIPT.name, c, a))
                self.assertTrue(j.marker.is_relative_to(t.study.ROOT))
