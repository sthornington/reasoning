import math
import unittest
from unittest.mock import patch

import dense_logic_conservation as study


class LogicConservation(unittest.TestCase):
    def setUp(self):
        self.sample = study.Sample(0, 1, False, (-1, 1, 0, 0))
        self.examples = [self.sample] * 4

    def test_rank_requires_two_strict_extrema(self):
        equal = (0, 0, 0, 0)
        c = self.sample.changes
        delta = [c, (1, -1, 0, 0), equal, (-1, 1, 1, 0)]
        self.assertEqual(study.summarize(self.examples, delta), (1, 1, 1, 3, 0))
        self.assertEqual(study.wins(self.examples, delta), set())
        self.assertEqual(study.wins(self.examples, [c] * 4), {0})
        near = (-0.5, 1, 0, 0)
        self.assertEqual(study.summarize([self.sample], [near]), (1, 0, 0, 1, 1))
        with self.assertRaises(ValueError):
            study.summarize(self.examples, [c])

    def test_polarity_and_stable_roles(self):
        names = tuple("ABCD")
        base = tuple(f"The holder is one of [{v}]." for v in names)
        change = list(base)
        change[1] = base[0]
        self.assertEqual(study.pair(0, names, change, base), self.sample)
        neg = lambda claims: [v.replace("is one", "is not one") for v in claims]
        swapped = study.pair(0, names, neg(change), neg(base))
        self.assertEqual(swapped.changes, (1, -1, 0, 0))
        self.assertTrue(swapped.negative)
        for invalid in (base, neg(base), neg(change)):
            with self.assertRaises(ValueError):
                study.pair(0, names, base, invalid)

    def test_numerical_stability(self):
        self.assertEqual(study.expected([1000.0] * 5), 2.0)
        self.assertEqual(study.expected([-1000] * 4 + [1000]), 4.0)
        for invalid in ([1, 2], [math.inf] * 5, [math.nan] * 5):
            with self.assertRaises(ValueError):
                study.expected(invalid)
        with self.assertRaises(ValueError):
            study.contrasts([[0] * 5] * 7)

    def test_ridge_control_and_pair_free_scoring(self):
        raw = [[1, 1, 1, 1, 1]] * 4 + [[2, 0, 1, 1, 1], [0, 2, 1, 1, 1]] + [[0] * 5] * 2
        x = study.contrasts(raw)
        y = [self.sample.changes]
        axis = study.fit(x, y)
        # Two opposite rows of squared length two give a nonzero eigenvalue of four.
        expected = 4 / (4 + study.RIDGE * 4 / 5)
        values = study.changes(raw, lambda r: study.dot(r, axis))
        self.assertAlmostEqual(values[0][0], -expected)
        self.assertAlmostEqual(values[0][1], expected)
        self.assertAlmostEqual(sum(axis), 0)
        shifted = study.fit(x, y, 1)
        self.assertAlmostEqual(shifted[0], -axis[0] / 2)
        with self.assertRaises(ValueError):
            study.fit(study.contrasts([[0] * 5] * 8), y)

    def test_folds_exclude_all_rotations(self):
        data = [[(1, -1, 0, 0, 0), (-1, 1, 0, 0, 0)] + [(0,) * 5] * 2] * 8
        y = [self.sample.changes] * 8
        folds = [(0,), (1,)]
        a = study.crossfit(data, y, folds)
        b = study.crossfit(data, [(0,) * 4] * 4 + y[4:], folds)
        self.assertEqual(a[:4], b[:4])
        self.assertNotEqual(a[4:], b[4:])
        for invalid in ([(0,), (0,)], [(0,)]):
            with self.assertRaises(ValueError):
                study.crossfit(data, y, invalid)

    def test_unavailable_data(self):
        with patch.object(study, "src") as src:
            src.OBSERVED.exists.return_value = False
            self.assertEqual(study.report(), [])

    @unittest.skipUnless(
        study.trial.marker(study.trial.RESET).is_file(), "Local archive required"
    )
    def test_local_snapshot_and_guards(self):
        lines = study.report()
        self.assertIn("| Expected count | 94 | 34 | 8 | 192 | 8 |", lines)
        self.assertTrue(
            any(
                line.startswith("| Fitted direction | 11 | 9 | 11 | 7 |")
                for line in lines
            )
        )
        for key in ("RIDGE", "FOLDS", "CODE", "RECORDS"):
            with patch.object(study, key, 0), self.assertRaises(ValueError):
                study.records()


if __name__ == "__main__":
    unittest.main()
