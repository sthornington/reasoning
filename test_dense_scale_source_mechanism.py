import unittest

import dense_scale_source_mechanism_report as r


class ResidualTrace(unittest.TestCase):
    def test_interacting_positions(self):
        scores = [9 * (k == 7) + 4 * ((k & 3) == 3) - 2 * bool(k & 4) for k in range(8)]
        for a, b in zip(r.contributions(scores), [5, 5, 1], strict=True):
            self.assertAlmostEqual(a, b)
        with self.assertRaises(ValueError):
            r.contributions(scores[1:])

    def test_direction_and_ties(self):
        def line(bit):
            return [
                (2, r.m.c.s.SOURCES[0]) if k & bit else (-1, r.m.VERDICT[0])
                for k in range(8)
            ]

        first, last = line(1), line(4)
        scores = r.describe([first], 5)
        self.assertEqual(scores[4:], [1, 1, 1, 0, 0, 0, 0, "supports"])
        self.assertEqual(r.describe([first], 24)[-1], "opposes")
        self.assertEqual(r.describe([first, last], 24)[-1], "inconclusive")
        self.assertEqual(r.describe([last], 24)[-1], "supports")
        self.assertEqual(r.describe([last], 14)[-1], "diagnostic")
        self.assertEqual(r.describe([first[::-1]], 5)[4], 0)

    def test_opening_and_correctness_are_distinct(self):
        a, b = r.m.c.s.SOURCES
        early = (-1, r.m.VERDICT[0])
        x = [early] * 8
        x[1] = (1, a)
        x[4] = (1, b)
        x[7] = (1, b)
        self.assertEqual(r.correct([x], [a]), [1, 1, 0, 0, 0])
        self.assertEqual(r.correct([x], [b]), [1, 0, 0, 1, 1])
        self.assertEqual(r.correct([x[::-1]], [a]), [0, 0, 0, 0, 0])

    def test_job_graph(self):
        marks = set()
        for j in r.m.jobs():
            self.assertIn(r.m.c.READY, j.requires)
            self.assertIn(r.m.native.BUILD, j.requires)
            self.assertNotIn(j.marker, marks)
            marks.add(j.marker)
        self.assertEqual(len(list(r.milestones())), 8)
        self.assertEqual(marks, set(r.milestones()))
