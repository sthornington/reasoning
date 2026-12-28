"""Matched changes of teacher, normalization and joint resampling."""

import unittest

import writer_identity as s


class Specificity(unittest.TestCase):
    def test_swap(self):
        def make(a, b):
            return {
                k: [[1, 4], [4, 16], [2 * x, 8 * x]]
                for k, x in zip(s.TEACHERS, [a, b], strict=True)
            }

        panel = {"one": make(0.8, 0.4), "two": make(0.2, 0.7)}
        for keys, sign in ((["one", "two"], 1), (["two", "one"], -1)):
            actual = s.advantage(panel, keys, [0, 1])
            for x, y in zip(actual, [0.6, 0.3, 0.45], strict=True):
                self.assertAlmostEqual(x, y * sign)
        panel["two"]["8B"][0][0] = 2
        with self.assertRaises(ValueError):
            s.advantage(panel, keys, [0, 1])

    def test_same_direction(self):
        files = s.e.files(24)
        panel = {
            k: {t: [[1] * 64, [i * i] * 64, [i] * 64] for t in s.TEACHERS}
            for i, k in enumerate(files["8B"] + files["14B"], start=1)
        }
        _, rows = s.evaluate(panel, files, draws=80)
        self.assertEqual(rows, [(0, 0, 0, 0, 0)] * 7)
        with self.assertRaises(ValueError):
            s.cosine([[1], [0], [0]], [0])
