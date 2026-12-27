import re
import unittest
from collections import Counter
from datetime import date

from distill_answers import aligned
from skills_probe import digest, generate_cases
from training_sets import sets, signature


class AnswerStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = sets()

    def test_disjoint(self):
        a, b, c = [set(map(signature, self.rows[s])) for s in ("fit", "dev", "test")]
        self.assertFalse(a & b or a & c or b & c)
        self.assertEqual((len(a), len(c)), (1536, 768))
        for s, n in [("fit", 384), ("test", 192)]:
            self.assertEqual(set(Counter(r.domain for r in self.rows[s]).values()), {n})
            self.assertEqual(len({r.uid for r in self.rows[s]}), n * 4)

    def test_independent_numbers(self):
        for s, rows in self.rows.items():
            for row in rows:
                numbers = list(map(int, re.findall("[0-9]+", row.prompt)))
                if row.domain == "anniversary":
                    a, b = date(*numbers[:3]), date(*numbers[3:])
                    self.assertEqual(
                        int(row.answer),
                        b.year - a.year - int(b < a.replace(year=b.year)),
                    )
                elif row.domain == "difference":
                    x, bonus, z = (
                        numbers if s != "dev" else [numbers[1], numbers[2], numbers[0]]
                    )
                    self.assertEqual(
                        int(row.answer), max(x + bonus, z) - min(x + bonus, z)
                    )
                elif row.domain == "rate":
                    x, y, z = numbers
                    self.assertEqual(int(row.answer), sum(x for _ in range(y)) - z)

    def test_source_intersection(self):
        rows = generate_cases("dev", 3, ["rate"])

        def src(drop, wrong):
            return {
                "digest": digest(rows),
                "rows": [
                    {"uid": r.uid, "pred": wrong, "done": i != drop, "correct": False}
                    for i, r in enumerate(rows)
                ],
            }

        sources = {"teacher": src(1, "X"), "self": src(2, "Y")}
        self.assertEqual(
            aligned(rows, sources), [(rows[0], {"teacher": "X", "self": "Y"})]
        )
        sources["teacher"]["digest"] = "bad"
        with self.assertRaises(ValueError):
            aligned(rows, sources)
