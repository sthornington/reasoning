import unittest
from collections import Counter

import logic_state as s


class DeductionStages(unittest.TestCase):
    def setUp(self):
        self.panel = s.g.panel("test")
        self.answers = {}
        for q in self.panel:
            rows = s.truth(q)
            self.answers[s.g.DIRECT, q.prompt] = q.gold
            self.answers[s.choose(q, q.counts)] = q.gold
            self.answers[s.count(rows)] = "".join(map(str, q.counts))
            for letter, bits in zip(q.choices, rows, strict=True):
                self.answers[s.judge(q, letter)] = bits

    def run_case(self):
        answers = self.answers

        class Engine:
            def generate(self, requests, budget):
                return [(answers[p], 8, True) for p in requests]

        actor = s.Replay(Engine())
        result = s.execute(actor, self.panel)
        self.assertEqual(s.replay(actor.calls), result)
        return actor, result

    def test_full_path(self):
        actor, result = self.run_case()
        self.assertEqual([len(x[2]) for x in actor.calls], [96, 384, 96, 96, 96, 96])
        self.assertEqual(result["rows"], 384)
        self.assertEqual(result["fixed"], 0)
        self.assertEqual(result["counts"], 96)
        for key in ("direct", "verified", "staged", "reading"):
            self.assertEqual(len(result[key]["both"]), 24)
        actor.calls[1][2][0][0] = "010"
        self.assertRaises(ValueError, s.replay, actor.calls)

    def test_missing_or_malformed_stays_unanswered(self):
        q = self.panel[0]
        self.answers[s.judge(q, q.choices[1])] = "10"
        actor, result = self.run_case()
        self.assertLess(len(actor.calls[2][2]), 96)
        self.assertLess(result["staged"]["right"], 96)
        self.assertEqual(result["reading"]["right"], 96)
        self.assertEqual(result["sum_control"], 96)
        self.assertEqual(result["verified"]["right"], result["valid"])

    def test_wrong_rows_cannot_receive_full_credit(self):
        for q in self.panel:
            bits = list(s.truth(q))
            for j, row in enumerate(bits):
                mixed = row[::-1]
                self.answers[s.judge(q, q.choices[j])] = mixed
                bits[j] = mixed
            self.answers[s.count(bits)] = "".join(map(str, q.counts))
        _, result = self.run_case()
        self.assertEqual(result["staged"]["right"], 96)
        self.assertLess(result["verified"]["right"], 96)
        self.assertEqual(result["verified"]["right"], result["tables"])

    def test_count_only_complete_fixed_choices(self):
        for i, q in enumerate(self.panel):
            self.answers[s.g.DIRECT, q.prompt] = q.choices[0] if i >= 4 else ""
        _, result = self.run_case()
        self.assertEqual(result["fixed"], 23)
        self.assertEqual(result["direct"]["flip"], 0)

    def test_no_answer_in_query_and_control_order(self):
        for split in s.g.SPLITS:
            for q in s.g.panel(split):
                s.truth(q)
                self.assertEqual(
                    s.judge(q, q.choices[0]),
                    s.judge(q._replace(need=0, gold="Z", counts=()), q.choices[0]),
                )
        actor, result = self.run_case()
        self.assertEqual(
            [r[0] for r in actor.calls],
            ["direct", "judge", "count", "choose", "count_control", "choice_control"],
        )
        self.assertEqual(result["tokens"]["judge"], 8 * 384)
        self.assertEqual(s.digits("0 1 0 1", 1), "0101")
        self.assertEqual(s.digits("0 1 0 2", 1), "")
        self.assertEqual(s.digits("A: 0123", 4), "")
        self.assertEqual(s.digits("0 1 2 3", 4), "0123")
        self.assertRaises(ValueError, s.truth, self.panel[0]._replace(counts=(0,) * 4))
        self.assertRaises(ValueError, s.replay, actor.calls + actor.calls)
        self.assertEqual(
            Counter(j.marker for j in s.jobs()), {s.marker(k): 1 for k in s.FILES}
        )
