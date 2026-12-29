import json
from unittest import TestCase
from unittest.mock import patch

import rule_product_alone as a
import rule_product_alone_report as report_alone
import rule_product_copy_report as report


class Independent(TestCase):
    def test_whole_number_occurrences_include_unfinished_answers(self):
        cases = [(None, "230")] * 6
        replies = [
            (" ", 2, True),
            ("none", 1, True),
            ("1230 2301", 7, True),
            ("230", 3, False),
            (" 230 ", 4, True),
            ("maybe 230 or 240", 9, True),
        ]
        self.assertEqual(report_alone.formatting(cases, replies), (1, 1, 2, 3, 2))
        self.assertRaises(ValueError, report_alone.formatting, cases, replies[:-1])

    def test_position_and_carry_errors(self):
        responses = [
            ["214", 4, True],
            ["282", 4, True],
            ["234", 4, True],
            ["252", 4, False],
        ]
        values = report_alone.digits([(18, 13)], responses)
        self.assertEqual(values, (1, 1, 0, 2, 0, 0, 0, 2, 1, 1))
        self.assertRaises(ValueError, report_alone.digits, [(18, 13)], responses[:-1])
        self.assertEqual(report_alone.digits([(20, 10)], responses)[5:8], (4, 4, 0))

    def test_robust(self):
        cases = {k: [[True, True] for _ in range(64)] for k in ("check", "wording")}
        cases["check"][0][1] = False
        cases["wording"][1][1] = False
        cases["wording"][63][1] = False
        self.assertEqual(report.stable(cases), set(range(1, 31)))

    def test_prompt_roundtrip(self):
        before = {"check": [([34, 81], [23])]}
        after = json.loads(json.dumps(before))
        with patch.object(a.d.f, "TOKEN_PIN", a.digest(before)):
            self.assertEqual(a.d.restore_inputs(after), before)
            after["check"][0][0][0] = 35
            self.assertRaises(ValueError, a.d.restore_inputs, after)

    def test_questions(self):
        self.assertEqual(
            a.digest(a.cases()),
            "5071c4f5a55544f2cb70760d212e0747fac676acb4dbbafb3eaf42d7c4f1444e",
        )
        old, fresh = a.pairs()
        self.assertEqual(old, tuple(a.q.examples()[32:]))
        self.assertEqual(
            len(set().union(*(a.keys(x, y) for x, y in (*a.q.examples(), *fresh)))), 192
        )
        self.assertEqual(len({p for p, _ in a.cases()}), 192)
        self.assertEqual(len({j.marker for j in a.jobs()}), len(a.ARMS))
        self.assertTrue(
            all(a.marker("teacher") in j.requires for j in list(a.jobs())[1:])
        )

    def test_measure(self):
        class Replies:
            def generate(self, inputs, budget):
                return [(answer, 4, True) for _, answer in a.cases()]

        rec = a.evaluate(Replies(), 24)
        self.assertEqual(a.digest(rec), a.digest(json.loads(json.dumps(rec))))
        self.assertEqual(len(a.scores(rec, 24)["both wordings"]), 32)
        rec["replies"][64][2] = False
        rec["replies"][130][0] += "."
        values = a.scores(rec, 24)
        self.assertEqual(len(values["both wordings"]), 30)
        self.assertEqual(len(values["new pairs"]), 31)
        self.assertEqual(len(values["replay"]), 64)
        rec["replies"][32][1] = 25
        self.assertRaises(ValueError, a.scores, rec, 24)
