"""Test causal-control specificity against exactly the same teacher pairs."""

import unittest

import signed_transfer as m


class Alignment(unittest.TestCase):
    def test_require_both_signs_and_subtract_absolute_paraphrase_change(self):
        values = {
            "Base": [2.0, 2.0, 1.0, 1.0, -1.0, 2.0, 1.0, 1.0],
            "Reverse clues": {"Clues": [0.0, 0.0, 0.0, 0.0, -2.0, 0.0, -2.0, 0.0]},
            "Equivalent": {"Clues": [2.0, 3.0, 1.0, 2.0, -1.0, 2.0, 1.0, 1.0]},
        }
        self.assertEqual(
            m.compare(values, {0, 1, 2}, {1, 2, 3}, {0, 1, 3}),
            [3, 2, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1],
        )
        self.assertRaises(ValueError, m.compare, values, {4}, set(), set())
        self.assertRaises(ValueError, m.complete, [True])
        self.assertRaises(ValueError, m.complete, [1, 0])

    def test_join_survives_shuffled_records_and_rejects_duplicates(self):
        for bench in m.swaps.PANELS.values():
            qs = m.swaps.cases(bench)
            records = [
                {"uid": q.uid, "pred": q.answer, "done": True, "correct": True}
                for q in reversed(bench.questions())
            ]
            self.assertEqual(m.answers(qs, records), set(range(48)))
            self.assertRaises(ValueError, m.answers, qs, records + [records[0]])
            self.assertRaises(ValueError, m.answers, qs, records[:-1])
            records[-1]["correct"] = False
            self.assertRaises(ValueError, m.answers, qs, records)
