"""Check identical-prefix controls and direction of each role intervention."""

from ctypes import c_float
from unittest import TestCase

import dense_three_weather_report as study

r = study.r


class Weather(TestCase):
    def setUp(self):
        self.tip = (1488, 34112, 1032, 99, 2)
        self.examples = [(0, 1, [], self.tip), (480, 1, [], self.tip)]
        self.trace = [(0.0, 1.0, 0.0, 0.0, 0.0, 0.5, *([0.0] * 18), 1.0)] * 16
        self.replies = [(self.tip, "ok")] * 16
        self.replies[0] = self.replies[14] = ((1, 2), "incorrect")

    def verify(self):
        return r.validate(
            self.replies,
            self.trace,
            {0: self.replies[0], 480: self.replies[1]},
            self.examples,
        )

    def test_disjoint(self):
        parts, trace = self.verify()
        first, rows = study.scores(parts, trace, self.examples)
        self.assertIn("| Quakes | 1 | 0 | 0 | 1 | 0.500 |", first)
        self.assertIn("| Quakes | source | 1 | 1 | 1 | 1 | 0 |", rows)
        self.assertIn("| Rain | source | 1 | 1 | 1 | 0 | 0 |", rows)
        self.assertIn("| Quakes | address | 1 | 1 | 1 | 0 | 0 |", rows)

    def test_invalid(self):
        for j in (3, 4, 10, 14):
            old = self.replies[j]
            self.replies[j] = ((1488, 1488, 2), "bad")
            with self.assertRaises(ValueError):
                self.verify()
            self.replies[j] = old
        self.trace[6] = (0.0,) * 25
        with self.assertRaises(ValueError):
            self.verify()

    def test_float_boundary(self):
        choices = [0.0] * 25
        choices[24] = c_float(0.7).value
        choices[5] = c_float(0.35).value
        choices[1] = 0.9
        self.assertEqual(study.stage(choices), 1)
        self.assertEqual(study.stage(choices, True), 5)
        choices[24] = 0.6999
        self.assertEqual(study.stage(choices), -1)

    def test_dependencies(self):
        build, test = r.jobs()
        self.assertIn(build.marker, test.requires)
        self.assertEqual(len(r.ORDER), 8)
        self.assertIn("arm==6 && saved==1", r.program())
        self.assertIn("arm==2 && step==1", r.program())
