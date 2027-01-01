"""Test single-symbol edits and the paired denominators of the work studies."""

import itertools
from types import SimpleNamespace
from unittest import TestCase

import dense_scale_work_suffix_report as report

s = report.s


class SuffixTests(TestCase):
    def test_symbols(self):
        for code in ("word", "ab", "ba"):
            labels, pairs = s.CODES["ab" if code == "ba" else code]
            for a, b in pairs:
                path = [314, 1601, a, 42]
                self.assertEqual(s.locate(code, path), (2, *labels, b))
                flipped = s.change(code, path, s.FLIP)
                self.assertEqual(flipped, [314, 1601, b, 42])
                self.assertEqual(s.change(code, flipped, s.FLIP), path)
                self.assertEqual(s.change(code, path, s.DROP), [314, 1601, 42])
                self.assertEqual(s.change(code, [a, b], s.FLIP), [a, a])
                self.assertIsNone(s.locate(code, [a, 9, 42]))
                self.assertEqual(s.change(code, [9, 42], s.DROP), [9, 42])
                self.assertEqual(s.change(code, [], s.FLIP), [])
                self.assertEqual(s.change(code, [a], s.DROP), [])
        self.assertIsNone(s.locate("ab", [51935]))
        self.assertRaises(ValueError, s.change, "word", [51935], "invalid")

    def test_pair_accounting(self):
        def question(i):
            return SimpleNamespace(
                uid=str(i),
                answer="A" if i % 2 == 0 else "B",
                side=i % 2,
                code="ba",
                group=str(i // 2),
                direction=0,
            )

        qs = list(map(question, range(4)))

        def records(text):
            return [[str(i), v, 2, True] for i, v in enumerate(text)]

        rows = {s.UNCHANGED: records("AAAB"), s.FLIP: records("BBAB")}
        gold = {"reversal": {("0", "ba", 0), ("1", "ba", 0)}}
        values, pairs = report.counts(qs, [[1349], [1349], [1349], []], rows, gold)
        self.assertEqual(values, [3, 3, 2, 1, 1])
        self.assertEqual(pairs, {("0", "ba", 0)})
        self.assertRaises(ValueError, report.counts, qs[::-1], [[1349]] * 4, rows, gold)

    def test_full_group_keys(self):
        h = report.earlier
        complete = h.split(
            {
                "answer": set(),
                "reversal": set(),
                "both": set(),
                "complete": {"compare-1"},
            }
        )[-1]
        self.assertEqual(
            h.grouped.change([["compare-1"]], set(), complete, complete), [[1]]
        )

    def test_sources(self):
        jobs = list(s.jobs())
        self.assertEqual(len(jobs), 3)
        self.assertEqual(jobs[-1].marker, s.marker(s.c.RESET))
        self.assertIn(s.w.marker(s.w.READ, s.c.RESET), jobs[0].requires)
        for left, right in itertools.pairwise(jobs):
            self.assertIn(left.marker, right.requires)
