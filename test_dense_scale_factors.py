"""Check crossed comparisons, output codes, exact restoration and energy measures."""

from collections import Counter
from itertools import product
from types import SimpleNamespace
from unittest import TestCase

import dense_scale_factor_analysis as a
import dense_scale_minimax_pairs as pairs


class FactorTest(TestCase):
    def test_patterns(self):
        coords = list(product((0, 1), repeat=2))
        patterns = Counter(
            pairs.classify(dict(zip(coords, v, strict=True)))
            for v in product((-1, 1), repeat=4)
        )
        self.assertEqual(
            patterns,
            {
                "constant": 2,
                "rule": 2,
                "premise": 2,
                "right": 1,
                "wrong": 1,
                "one": 4,
                "three": 4,
            },
        )
        self.assertEqual(pairs.classify(dict.fromkeys(coords, 0)), "invalid")
        self.assertRaises(ValueError, pairs.classify, dict.fromkeys(coords, 2))
        self.assertRaises(ValueError, pairs.classify, dict.fromkeys(coords[1:], 1))
        change = pairs.changes(
            {1: "right", 2: "wrong", 3: "same"},
            {1: "same", 2: "same", 3: "right"},
            {1, 3},
        )
        self.assertEqual(change, [[0, 1, 0, 0], [1, 0, 0, 0], [0] * 4, [0] * 4])

    def test_components(self):
        import numpy as np

        co = np.array([[2, 3, -5, 7], [-1, 2, 4, 1]])
        out = co @ a.H
        np.testing.assert_array_equal(a.components(out), co)
        np.testing.assert_array_equal(a.components(out[:, :, None]), co[:, :, None])
        self.assertRaises(ValueError, a.components, out[:, 1:])
        self.assertRaises(ValueError, a.components, [[0, 1, np.inf, 3]])
        self.assertEqual(a.score(np.array([[0, 1, 2, 3]])), 0)

    def test_oracles(self):
        import numpy as np

        base = np.array([[0, 0, 0, 2]] * 3)
        changes = np.array([[5, 0, 0, 2], [0, 3, 0, 2], [0, 0, 0, -2]])
        self.assertEqual(a.diagnose(base, changes), [2, 0, 1, 1, 1, 0, 1, 3])
        self.assertEqual(a.diagnose(base, base), [3] * 8)

    def test_codes(self):
        import numpy as np

        qs = []
        rows = []
        for code, pos, neg in (
            ("ab", "A", "B"),
            ("ba", "B", "A"),
            ("word", "YES", "NO"),
        ):
            for i, j in [(1, 1), (0, 1), (1, 0), (0, 0)]:
                q = SimpleNamespace(
                    group=1,
                    code=code,
                    side=i,
                    direction=j,
                    answer=pos if i == j else neg,
                )
                qs.append(q)
                sign = 1 if i == j else -1
                x = sign if code == "ab" else -sign
                rows.append([x, 0, 0, 0, 0, -sign])
        co = a.margins(qs, rows, a.indices(qs))
        np.testing.assert_array_equal(co, [[0, 0, 0, 1]] * 3)
        self.assertRaises(ValueError, a.indices, qs[:-1])
        self.assertRaises(ValueError, a.indices, qs + qs)
        qs[0].answer = "B"
        self.assertRaises(ValueError, a.indices, qs)

    def test_alignment(self):
        import numpy as np

        x = np.ones((2, 4, 3))
        self.assertEqual(a.compare(x, -2 * x), [[9, -1, 2]] * 4)
        self.assertRaises(ValueError, a.compare, x, x * 0)
        self.assertRaises(ValueError, a.compare, x * 0, x)
        self.assertRaises(ValueError, a.validate, {})
        self.assertEqual(a.job().requires, (a.tr.stage().marker(a.tr.c.RESET),))
