import unittest

import dense_curve_report as report

hold, rank = report.hold, report.rank


class Curvature(unittest.TestCase):
    def test_selection(self):
        import numpy as np

        x = np.array([[2.0, 2.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
        target = np.array([2.0, 1.0])
        sel = rank.rank(x, target, 2)
        self.assertEqual(sel["greedy"], [0, 2])
        self.assertEqual(sel["size"], [0, 1])
        self.assertEqual(len(set(sel["random"])), 2)
        self.assertEqual(rank.rank(x, target, 2), sel)
        scores = rank.reconstruct(x, target, sel)
        self.assertEqual(scores["greedy"], 0)
        self.assertEqual(scores["size"], 1)
        self.assertEqual(scores["all"], 0.8)
        self.assertEqual(target.tolist(), [2.0, 1.0])
        with self.assertRaises(ValueError):
            rank.rank(x, target, 5)
        with self.assertRaises(ValueError):
            rank.reconstruct(x, np.zeros(2), sel)

    def test_second_differences(self):
        import numpy as np

        data = {}
        for dose, key in enumerate(("zero", "original", "double")):
            data[key] = {
                "feature": np.array([[dose * dose, 2 * dose]]),
                "base": np.array([[dose * dose, 2 * dose]]),
                "adapter": np.array([[0, dose]]),
            }
        w = np.array([[1.0, 2.0], [-1.0, -2.0]])
        terms, target = rank.design(data, [0], w, w)
        self.assertEqual(terms.tolist(), [[2.0, 0.0], [-2.0, 0.0]])
        self.assertEqual(target.tolist(), [2.0, -2.0])

    def test_criteria(self):
        def s(ok, same):
            return [0] * 4 + [ok, ok, same]

        ref = s(70, 40)
        full = s(120, 4)
        random = s(72, 36)
        self.assertTrue(report.useful(ref, full, s(73, 22), random))
        self.assertFalse(report.useful(ref, full, s(73, 23), random))
        self.assertFalse(report.useful(ref, full, s(72, 20), random))
        self.assertFalse(report.prefer(s(74, 22), s(73, 22)))
        self.assertTrue(report.prefer(s(74, 21), s(74, 22)))

    def test_order_and_replay(self):
        rows = [[i] + [0.0] * 10 for i in range(18)]
        baseline = {
            k: rows[i::9] for k, i in (("unchanged", 0), ("zero", 1), ("double", 5))
        }
        values = hold.validate(rows, baseline, 2)
        self.assertEqual(values["greedy zero"], rows[2::9])
        self.assertEqual(values["random double"], rows[8::9])
        rows[14] = rows[0]
        with self.assertRaises(ValueError):
            hold.validate(rows, baseline, 2)
        self.assertIn(rank.marker(rank.ORIG), rank.job(rank.NEW).requires)
        for k in rank.audit.PANELS:
            self.assertIn(rank.marker(k), hold.job(k).requires)
