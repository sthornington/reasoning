import unittest
from unittest.mock import patch

import dense_opening_rule as m


class Rule(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(m.overlap({0, 1, 2}, {0, 2, 4}, {0, 1, 5}), [3, 3, 2, 1, 1, 1])
        self.assertEqual(m.overlap(set(), {1}, {2}), [1, 0, 0, 0, 0, 0])

    def test_prerequisites(self):
        jobs = list(m.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 3)
        for j in jobs:
            self.assertIn(m.g.TEACHER, j.requires)
            self.assertIn(m.ref.marker(m.n.z.SELF), j.requires)
            self.assertIn(m.m.DONE, j.requires)

    def test_independent_reset(self):
        records = {
            mode: {
                "rows": [{"pred": "A", "done": True}],
                "calls": [[1, [[18, "closed"]]]],
            }
            for mode in m.n.p.ORDERS
        }
        with (
            patch.object(m.ref, "compare", return_value=["a"]),
            patch.object(m, "read", return_value={"data": records}),
        ):
            self.assertEqual(m.score(records, {}, m.m.RESET), ["a"])
            other = {
                k: {**v, "calls": [[1, [[19, "closed"]]]]} for k, v in records.items()
            }
            with self.assertRaises(ValueError):
                m.score(other, {}, m.m.RESET)
