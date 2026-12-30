import unittest
from types import SimpleNamespace as NS

import dense_rule_reversal as r


class Reversal(unittest.TestCase):
    def test_identity(self):
        names = ["A", "B", "C", "D"]
        signs = [((0,), False), ((1,), True), ((2, 3), True), ((0, 2), False)]
        qs = [
            NS(prompt=r.g.render(names, clauses, n), answer=y, required=n)
            for clauses, ys in [(signs, ["A", "B"]), (r.g.negate(signs), ["B", "A"])]
            for n, y in zip((1, 3), ys, strict=True)
        ]
        ids = r.partners(qs)
        self.assertEqual(ids, [3, 2, 1, 0])
        for q in qs:
            self.assertEqual(r.rewrite(r.rewrite(q.prompt)), q.prompt)
        results, both = r.summarize(qs, ["a", "b", "c", "a"], ids, {0, 2, 3})
        self.assertEqual(results[0], [1, 1, 2, 1, 0, 2, 1, 2, 1, 0])
        self.assertEqual(results[1], [3, 2, 1, 0, 1, 1, 1, 1, 0, 0])
        self.assertEqual(both, [0, 1, 1, 0, 0])
        qs[0].answer = "B"
        with self.assertRaises(ValueError):
            r.partners(qs)
        with self.assertRaises(ValueError):
            r.rewrite("Exactly one of two.")
