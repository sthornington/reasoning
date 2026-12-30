"""Check generated clues, matched answers, and accounting independently of inference."""

import re
import unittest
from collections import Counter

import dense_count_rule as g
import dense_count_rule_report as r
import dense_count_rule_trial as t


class RuleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qs = g.generate(5811)
        cls.answers = [q.answer.casefold() for q in cls.qs]

    def test_read_rendered_problems(self):
        designs = set()
        winners = Counter()
        for i in range(0, len(self.qs), 4):
            parsed = []
            for q in self.qs[i : i + 4]:
                clues = re.findall(
                    r"The holder is (not )?one of \[([A-Za-z, ]+)\]\.", q.prompt
                )
                self.assertEqual(len(clues), 4)
                counts = tuple(
                    sum(
                        (name in names.split(", ")) != bool(neg) for neg, names in clues
                    )
                    for name in q.names
                )
                self.assertEqual(counts, q.scores)
                need = 1 if "Exactly one " in q.prompt else 3
                self.assertIn({1: "Exactly one ", 3: "Exactly three "}[need], q.prompt)
                self.assertEqual(
                    [
                        name
                        for name, n in zip(q.names, counts, strict=True)
                        if n == need
                    ],
                    [q.answer],
                )
                winners[q.domain, need, q.names.index(q.answer)] += 1
                parsed.append(
                    tuple(
                        (tuple(q.names.index(v) for v in names.split(", ")), bool(neg))
                        for neg, names in clues
                    )
                )
            self.assertEqual(
                parsed, [parsed[0], parsed[0], g.negate(parsed[0]), g.negate(parsed[0])]
            )
            designs.add(g.identity(parsed[0]))
        self.assertEqual(len(designs), 56)
        self.assertEqual(len(winners), 16)
        self.assertEqual(set(winners.values()), {14})
        self.assertNotEqual(g.generate(71), self.qs)

    def test_reject_edits(self):
        q = self.qs[0]
        for changed in (
            q._replace(names=q.names[::-1]),
            q._replace(prompt=q.prompt + "!"),
            q._replace(required=3),
            q._replace(answer=self.qs[1].answer),
        ):
            with self.assertRaises(ValueError):
                g.validate([changed, *self.qs[1:]])

    def test_decision_accounting(self):
        gold = r.measure(self.qs, self.answers)
        self.assertEqual(
            [len(gold[0][key]) for key in r.METRICS], [56, 112, 112, 112, 112, 28, 28]
        )
        highest = [q.names[q.scores.index(max(q.scores))].casefold() for q in self.qs]
        greedy = r.measure(self.qs, highest)
        self.assertEqual(
            [len(greedy[0][key]) for key in r.METRICS], [0, 0, 0, 0, 84, 28, 0]
        )
        for v in greedy[1].values():
            self.assertEqual(v["max"], v["nonmax"])
            self.assertEqual(v["count-same"], 56)
        constant = r.measure(self.qs, [q.names[0].casefold() for q in self.qs])
        self.assertEqual(len(constant[0]["equivalent"]), 28)
        self.assertFalse(constant[0]["count"])
        lines = r.lines(
            {r.TEACHER: gold, t.z.START: greedy, t.z.SELF: gold, t.z.SWAP: gold}
        )
        self.assertIn("| swap | dual | count | 112 | 112 | 0 | 112 | 0 |", lines)
        self.assertIn("| swap | self | groups | 56 | 56 | 0 | 0 | 0 |", lines)
        for table in "\n".join(lines).split("\n\n"):
            if table.startswith("|"):
                self.assertEqual(
                    len({line.count("|") for line in table.splitlines()}), 1
                )

    def test_nonanswers(self):
        bad = ["", "invalid", *self.answers[2:]]
        scores, counts = r.measure(self.qs, bad)
        self.assertEqual(counts[g.TIED]["missing"], 2)
        self.assertEqual(counts[g.TIED]["equivalent-both"], 54)
        self.assertEqual([len(scores[k]) for k in r.METRICS[:3]], [55, 111, 110])
        with self.assertRaises(ValueError):
            r.measure(self.qs, bad[:-1])

    def test_teacher_budget(self):
        cases = self.qs[:2]
        first, second = [(q.uid, q.answer, 768, True) for q in cases]
        calls = [(0.3, [(768, "native")] * 2)]
        self.assertEqual(
            g.validate_rows(cases, [first, second], calls), self.answers[:2]
        )
        for rows, log in (
            ([second, first], calls),
            ([first, second], [(0.3, [(768, "early")] * 2)]),
            ([first, second], []),
            ([(*first[:3], False), second], calls),
            (
                [(*first[:2], 769, True), second],
                [(0.3, [(769, "native"), (768, "native")])],
            ),
        ):
            with self.assertRaises(ValueError):
                g.validate_rows(cases, rows, log)

    def test_queue(self):
        prep, teacher = g.jobs()
        self.assertIn(prep.marker, teacher.requires)
        self.assertIn(g.t.TEACHER, teacher.requires)
        variants = list(t.jobs())
        self.assertEqual(
            [k.key for k in variants[:2]], ["count-rule-dual", "count-rule-local"]
        )
        for job in variants:
            self.assertIn(g.TEACHER, job.requires)
        for job in variants[2:]:
            self.assertIn(t.z.READY, job.requires)
