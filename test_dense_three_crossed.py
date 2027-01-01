"""Require relevance to change solely with the requested record or path."""

from itertools import pairwise
from unittest import TestCase

import dense_three_crossed_report as report
import dense_three_gap_fresh as fresh

t = report.trial
d = t.cases


class Crossed(TestCase):
    def test_matched(self):
        qs = d.questions()
        self.assertEqual(len(qs), 1536)
        self.assertEqual(d.reference().N, len(qs))
        self.assertEqual(d.reference().LIMIT, 24)
        self.assertTrue(
            {q.prompt for q in qs}.isdisjoint(q.prompt for q in fresh.questions())
        )
        for i in (0, 1, 2, 3):
            names = ["A101", "P322", "C111", "B211", "F123", "U222"]
            for family in d.panel.FAMILIES:
                vals = 45, 10, [42, 44], [47, 49]
                v = [i // 2, i % 2]
                a = d.scenario(family, names, vals, v, [1, 3, 0, 2], 0, 1)
                b = d.scenario(family, names, vals, v, [1, 3, 0, 2], 1, 1)
                self.assertEqual(a[0], b[0])
                self.assertNotEqual(a[1], b[1])
                self.assertEqual([a[2], b[2]], list(map(bool, v)))

    def test_no_wrong_record_shortcut(self):
        qs = d.questions()
        gold = [[q.uid, q.answer, 1, True, None] for q in qs]
        wrong = [
            [
                q.uid,
                d.s.CODES[q.code][int(int(q.group.split("-")[1][1]) != q.direction)],
                1,
                True,
                None,
            ]
            for q in qs
        ]

        def results(items):
            hits, false = report.measure(qs, items)
            return [len(hits[k]) for k in report.UNITS] + [len(false)]

        self.assertEqual(results(gold), [1536, 768, 768, 768, 384, 128, 0])
        self.assertEqual(results(wrong), [768, 0, 0, 0, 0, 0, 768])
        bad = [r[:] for r in gold]
        bad[0][3] = False
        self.assertEqual(results(bad), [1535, 767, 767, 766, 382, 126, 0])
        allfiles = {a: gold for a in (report.TEACHER, *t.ORDER[:-1])}
        signs = {
            a: [1 if q.answer in ("A", "YES") else -1 for q in qs] for a in t.ORDER[:-1]
        }
        lines = report.compare(qs, allfiles, signs)
        self.assertIn("| ridge | joined | 768 | 768 | 768 | 0 | 0 | 0 |", lines)

    def test_chain(self):
        jobs = list(t.jobs())
        self.assertEqual([j.marker for j in jobs], [t.marker(a) for a in t.ORDER])
        self.assertIn(d.READY, jobs[0].requires)
        for x, y in pairwise(jobs):
            self.assertIn(x.marker, y.requires)
        self.assertEqual(t.native(t.LONG), t.prior.control.runner)
        self.assertEqual(t.native(t.fit.FULL), t.prior.runner)
        self.assertEqual(t.stage().gain.BASE, t.fit.BASE)
        self.assertNotEqual(t.stage().ROOT, t.source.stage().ROOT)
        with self.assertRaises(ValueError):
            t.marker("other")
