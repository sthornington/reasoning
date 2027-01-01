import json
import unittest

import numpy as np

import dense_three_syntax_report as r

s = r.study
d = s.data


class Factorial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qs = d.questions()
        cls.sub = cls.qs[d.section(d.FLIGHT)]
        cls.index = d.pairs(cls.sub)

    def test_overlap(self):
        old = {q.prompt for q in d.known.questions()}
        self.assertEqual(len(self.qs), 3072)
        self.assertEqual(len(old & {q.prompt for q in self.qs}), 768)
        first, second = (self.qs[d.section(p)] for p in d.PANELS)
        self.assertEqual(d.pairs(first), d.pairs(second))
        self.assertTrue(
            all(a.answer == b.answer for a, b in zip(first, second, strict=True))
        )

    def test_counterpart(self):
        own, other = s.exchange(self.index)
        for (k, n, x, y, q, direction, c), i in self.index.items():
            self.assertEqual(own[i], self.index[d.TRAVEL, n, x, y, q, direction, c])
            self.assertEqual(
                other[i], self.index[d.TRAVEL, n, x, y, 1 - q, direction, c]
            )
            a = self.sub[i]
            self.assertEqual(self.sub[own[i]].answer, a.answer)
            self.assertEqual(
                a.prompt.split(". ")[0], self.sub[own[i]].prompt.split(". ")[0]
            )

    def test_interaction(self):
        n = len(self.sub)
        weights = np.ones((n, 4))
        a = s.changes(
            (None, weights, 2 * weights), (None, 3 * weights, 5 * weights), self.index
        )
        for name, expected in zip(s.MODES, (0, 8, 24, 20, 60, 60), strict=True):
            np.testing.assert_array_equal(a[name], np.full(n, expected))
        with self.assertRaises(KeyError):
            s.exchange({next(k for k in self.index if k[0] == d.FRONT): 0})

    def test_counts(self):
        correct = np.array([1 if q.answer in ("YES", "A") else -1 for q in self.sub])
        result = s.analyze(self.sub, self.index, np.zeros(len(self.sub)), correct)
        json.dumps(result)
        for k in d.KINDS:
            self.assertEqual(result[k], [384, 192, 192, 96, 32, 2, 0, 192])

    def test_isolation(self):
        jobs = [*s.capture.jobs(), *s.jobs()]
        self.assertEqual(len({j.marker for j in jobs}), 7)
        for p in d.PANELS:
            for cut in s.capture.CUTS:
                z = s.capture.stage(p, cut)
                self.assertEqual(z.N, 1536)
                self.assertEqual(len(z.REPEATS), 64)
                self.assertNotEqual(z.READY, s.capture.source.marker(cut))
                self.assertEqual(z.EXE, s.capture.source.EXE)


if __name__ == "__main__":
    unittest.main()
