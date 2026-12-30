import unittest
from types import SimpleNamespace as Q
from unittest.mock import patch

import dense_opening as m
import dense_opening_report as r
import dense_opening_trial as n


class Opening(unittest.TestCase):
    def test_intersection(self):
        cases = [Q(answer="a")] * 5
        a, b = ("A", 4, True), ("b", 5, True)
        self.assertEqual(
            r.intersection(
                cases, [True] * 4 + [False], [a, a, b, b, b], [a, b, a, b, b]
            ),
            [1, 1, 1, 1],
        )

    def test_fixed_from_fit(self):
        fit = [(44, 45), (45, 44)] * 48
        results = m.analyze(fit + [(99, 100)] * 128 + fit[:32])
        self.assertEqual(
            results,
            {"tokens": [44, 45], "votes": [48, 96], "held": [0, 0], "unique": [2, 1]},
        )
        with self.assertRaises(ValueError):
            m.analyze(fit + [(99, 100)] * 160)
        with self.assertRaises(ValueError):
            m.select([(35, 91)] * 96)

    def test_reset(self):
        records = {
            mode: {
                "rows": [{"pred": "A", "done": True}],
                "calls": [[1, [[18, "closed"]]]],
            }
            for mode in n.p.ORDERS
        }
        with (
            patch.object(n.old, "check_orders", return_value=True),
            patch.object(n, "read", return_value={"data": records}),
        ):
            self.assertTrue(n.verify(records, {}, m.RESET))
            other = {
                k: {**v, "calls": [[1, [[19, "closed"]]]]} for k, v in records.items()
            }
            with self.assertRaises(ValueError):
                n.verify(other, {}, m.RESET)

    def test_program(self):
        code = n.source()
        self.assertIn("fixed_opening==-1 ? next(-1)", code)
        self.assertIn("step(next(i-lanes))", code)
        self.assertEqual(n.choice(m.RESET), -1)
        self.assertEqual(len({j.marker for j in n.jobs()}), 4)

    def test_turnover(self):
        questions = [
            Q(split=name, group=i // (2 if name == "negation" else 6), answer="A")
            for name, size in m.t.gen.SPLITS.items()
            if name != "fit"
            for i in range(size)
        ]
        wrong = ("B", 5, True, "closed")
        right = ("a", 8, True, "closed")
        base = [right, wrong] + [wrong] * 126
        test = [wrong, right] + [right] * 126
        scores, usage = r.tally(questions, [True] * 127 + [False], test, base)
        self.assertEqual(scores[0], ("all", [127, 127, 126, 1, 126, 1]))
        self.assertEqual(sum(usage[:2]), 31)
