import unittest
from types import SimpleNamespace

import rule_balance_exchange as x
import rule_conservation as c
import rule_exchange_report as report


class Arithmetic(unittest.TestCase):
    def test_four_perturbations(self):
        qs = x.cases()
        self.assertEqual(len(qs), 96)
        for i in range(0, len(qs), 4):
            a, b, d, e = [int(v.answer) for v in qs[i : i + 4]]
            self.assertEqual((a - 1, b, d, e + 1), (b,) * 4)
            for bit in (1, 2):
                self.assertEqual(
                    sum(
                        j != k
                        for j, k in zip(qs[i].prompt, qs[i ^ bit].prompt, strict=True)
                    ),
                    1,
                )
        self.assertEqual(x.numeric(" 120 "), "120")
        self.assertEqual(x.numeric("x123"), "")
        self.assertEqual(x.numeric("123.0"), "")

    def test_work_length_and_side(self):
        groups = {
            name: [[10 + i] * (2 + role + i % 4) for i in range(96)]
            for role, name in enumerate(x.ROLES)
        }
        counts = x.lengths(groups)
        self.assertEqual(counts, [2] * 24)
        for m, bit in x.ALTER.items():
            rows = x.branches([[7]] * 96, groups["shield"], counts, m)
            for j, row in enumerate(rows):
                self.assertEqual(row, [7] + [10 + (j ^ bit)] * 2 + x.live.reserve.END)
        self.assertRaises(ValueError, x.lengths, {"shield": groups["shield"]})

    def test_tallies_and_duplicates(self):
        qs = [SimpleNamespace(answer=str(y)) for y in (82, 81, 81, 80)]
        good = [q.answer for q in qs]
        bad = ["81", "82", "80", "81"]
        self.assertEqual(report.measures(qs, good), [4, 0, 2, 2, 2, 2, 1, "—"])
        self.assertEqual(report.measures(qs, bad, 1), [0, 0, 0, 2, 0, 0, 0, 4])
        self.assertEqual(report.compare(qs, good, bad), [4, 0, 0, 4, 0, 1, 0])
        self.assertRaises(ValueError, report.measures, qs, good[:-1])
        rows = {"answers": good * 24, "work": [[11, 21]] * 96}
        x.validate("draft", rows)
        rows["work"][0] = [11, 35]
        self.assertRaises(ValueError, x.validate, "draft", rows)

    def test_wrong_offset(self):
        def value(p):
            return {"done": True, "pred": p, "correct": False}

        for p, category in (
            ("0", "larger"),
            ("1", "offset"),
            ("2", "same"),
            ("3", "reverse"),
            ("1a", "invalid"),
        ):
            self.assertEqual(c.change(value("2"), value(p)), category)
