import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import dense_rule_deadline as m
import dense_rule_deadline_report as r


class Deadline(unittest.TestCase):
    def test_boundary(self):
        full = [6] * 741
        self.assertEqual(m.continuation(full, False), ("limit", full + m.END, 24))
        self.assertEqual(m.continuation([4, 11], True), ("early", [4] + m.END, 24))
        closed = full[:740] + [13]
        self.assertEqual(m.continuation(closed, False), ("closed", closed, 27))
        self.assertEqual(
            m.continuation([4, 13, 7, 2], True), ("closed", [4, 13, 7, 2], 0)
        )
        for ids, stop in (
            ([2], False),
            ([11, 2], True),
            ([4], False),
            ([4], True),
            ([], True),
        ):
            with self.assertRaises(ValueError):
                m.continuation(ids, stop)

    def test_final_only(self):
        tok = NS(decode=lambda seq, **kwargs: "".join(map(str, seq)))
        self.assertEqual(
            m.complete(tok, [99, 13, 4, 2], True, [], True), ["4", 4, True, "closed"]
        )
        self.assertEqual(
            m.complete(tok, [99, 2], True, [8, 11], True), ["8", 7, True, "early"]
        )
        self.assertEqual(
            m.complete(tok, [99] * 741, False, [8] * 24, False),
            ["", 768, False, "limit"],
        )
        self.assertEqual(
            m.complete(tok, [99] * 740 + [13], False, [5, 11], True),
            ["5", 743, True, "closed"],
        )
        with self.assertRaises(ValueError):
            m.complete(tok, [12, 13, 2], True, [12, 11], True)

    def test_batch_restores_input_order(self):
        tok = NS(
            encode=lambda *a, **k: [13],
            decode=lambda x, **k: "Response:" if x == m.PREFIX else str(x[0]),
            apply_chat_template=lambda *a, **k: "prompt",
        )

        def response(engine, prompts, cap):
            if cap == 741:
                return [
                    ([1], [99, 13, 4, 2], True),
                    ([1], [4] * 740 + [13], False),
                    ([1], [11], True),
                    ([1], [4] * 741, False),
                ]
            if cap == 27:
                self.assertEqual(len(prompts), 1)
                return [([], [7, 11], True)]
            self.assertEqual(cap, 24)
            self.assertEqual(
                [x["prompt_token_ids"][-3:] for x in prompts], [m.END, m.END]
            )
            return [([], [5, 11], True), ([], [6, 2], True)]

        qs = [NS(uid=i, prompt="q") for i in range(4)]
        with patch.object(m, "sample", side_effect=response):
            rows = m.generate(NS(tok=tok), qs)
        self.assertEqual(
            m.validate(qs, {"rows": rows, "seconds": [1]}), ["4", "7", "5", "6"]
        )
        self.assertEqual([r[-1] for r in rows], ["closed", "closed", "early", "limit"])
        rows[-1][2] = 900
        with self.assertRaises(ValueError):
            m.validate(qs, {"rows": rows, "seconds": [2]})

    def test_disjoint(self):
        qs = [NS(names=("A", "B"), answer="B")] * 4
        values = r.classify(
            qs, ["a", "b", "c", ""], [[0, 0, 1, True]] * 3 + [[3, "", 768, False]]
        )
        self.assertEqual(
            values, {"correct": {1}, "wrong name": {0}, "other": {2}, "unfinished": {3}}
        )
        self.assertIn(m.g.TEACHER, m.job().requires)

    def test_mentions_are_distinct_whole_names(self):
        q = NS(names=("May", "Ann", "Rex", "Kai"), answer="Ann")
        self.assertEqual(r.mentions(q, "Anna"), "none")
        self.assertEqual(r.mentions(q, "Ann. ANN!"), "correct only")
        self.assertEqual(r.mentions(q, "Rex!"), "wrong only")
        self.assertEqual(r.mentions(q, "Ann, Kai"), "several")

    def test_format_check_accepts_only_agreeing_wrappers(self):
        names = ("Ann", "May")
        self.assertEqual(r.unwrapped(names, " MAY "), ("may", "plain"))
        self.assertEqual(r.unwrapped(names, r"\boxed{Ann}"), ("ann", "boxed"))
        for marker in ("</think>", "[/THINK]"):
            self.assertEqual(
                r.unwrapped(names, "Ann.\n" + marker + "ANN"), ("ann", "repeated")
            )
        for text in (
            "",
            "Ann!",
            "Ann </think> May",
            r"\boxed{no}",
            "not Ann",
            "Ann May",
        ):
            self.assertEqual(r.unwrapped(names, text), ("", "other"))


class FiveFormatting(unittest.TestCase):
    def test_same_rule_and_teacher_denominator(self):
        import dense_five_rule_report as five

        qs = five.f.generate(87110)
        gold = [q.answer for q in qs]
        kid = gold.copy()
        gold[-3] = gold[-3] + ". </think> " + gold[-3]
        kid[-3] = kid[-3] + " [/THINK] " + kid[-3]
        gold[-2] = kid[-2] = "\\boxed{" + gold[-2] + "}"
        gold[-1] = qs[-2].answer
        kid[-4] += " [/THINK] " + qs[-3].answer
        lines = five.format_check(qs, [("120B", gold), ("kid", kid)])
        self.assertIn("| 120B | 1 | 1 | 223 | 223 | 111 | 111 | 55 |", lines)
        self.assertIn("| kid | 1 | 1 | 223 | 222 | 110 | 111 | 55 |", lines)
        with self.assertRaises(ValueError):
            five.format_check(qs, [("kid", kid)])
