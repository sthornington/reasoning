"""Confirm byte assembly and paired contrasts for a complete six-site design."""

import hashlib
from io import BytesIO
from unittest import TestCase

import dense_scale_factorial_report as report

f = report.study


class FactoringTest(TestCase):
    def test_enumerate(self):
        self.assertEqual(len(f.NEW), 50)
        self.assertEqual(len(f.OLD), 14)
        self.assertEqual(set(f.LABELS), set(range(64)))
        self.assertEqual(len(set(f.LABELS.values())), 64)
        tasks = list(f.jobs())
        self.assertEqual(len(tasks), 52)
        self.assertEqual(len({item.key for item in tasks}), 52)
        self.assertEqual(len({item.marker for item in tasks}), 52)
        for item in tasks[:-1]:
            self.assertIn(item.marker, tasks[-1].requires)

    def test_compose(self):
        a = bytes(range(30))
        b = a[::-1]
        spans = [(3, 6, 1), (6, 11, 4), (15, 18, 4), (21, 30, 8)]
        for mask in range(64):
            expected = bytearray(a)
            for x, y, bit in spans:
                if mask & bit:
                    expected[x:y] = b[x:y]
            output = BytesIO()
            sha = f.compose((a, b), spans, mask, output)
            self.assertEqual(sha, hashlib.sha256(expected).hexdigest())
            self.assertEqual(output.getvalue(), expected)
        for bad in ([(2, 2, 4)], [(2, 5, 1), (3, 6, 2)], [(1, 4, 7)], [(0, 31, 4)]):
            self.assertRaises(ValueError, f.compose, (a, b), bad, 0)

    def test_known_effects(self):
        scores = {}
        for m in range(64):
            a, b, c = (int(bool(m & f.BITS[k])) for k in (1, 4, 13))
            scores[m] = 3 * a - 2 * b + 9 * a * b - 15 * a * b * c
        self.assertEqual(len(report.differences(scores, 4)), 32)
        self.assertEqual(
            report.summarize(report.differences(scores, 1, 4)),
            [16, 8, 0, 8, -6, "1.500", 9],
        )
        self.assertEqual(
            report.differences(scores, 1, 4), report.differences(scores, 4, 1)
        )
        self.assertEqual(report.differences(scores, 1, 15), [0] * 16)
        self.assertRaises(ValueError, report.differences, scores, 4, 4)
        scores.pop(0)
        self.assertRaises(ValueError, report.differences, scores, 1)
