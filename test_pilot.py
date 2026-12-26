import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO

from infer import final_text
from pilot import Attempt, attempts, group_key, refined_pairs
from report import kernel_comparison, paired
from retrieval_probe import refine
from tasks import Search, Task


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.task = Task(
            "u",
            "fiction",
            "Age of author of Birds?",
            ("20",),
            ("Birds by Lex, published 1920.", "Lex born 1900."),
            ("Birds by Lex, published 1925.", "Lex born 1900."),
            "25",
        )
        self.search = Search(list(self.task.evidence))

    def test_search(self):
        variant = Attempt(self.task, "search")
        self.assertIsNone(variant.step(("SEARCH Birds", 4, True), self.search))
        self.assertEqual(variant.docs, self.search.docs[:1])
        self.assertIsNone(variant.step(("SEARCH Lex birth", 4, True), self.search))
        self.assertEqual(variant.docs, self.search.docs)
        row = variant.step(("20.", 2, True), self.search)
        self.assertTrue(row["correct"])
        self.assertEqual(row["support_count"], 2)
        self.assertEqual(row["tokens"], 10)

    def test_staged(self):
        variant = next(attempts([self.task], self.search, staged=True))
        self.assertNotIn("1900", variant.prompt()[1])
        self.assertIsNone(variant.step(("Birds", 2, True), self.search))
        self.assertIn("Lex", variant.prompt()[1])
        self.assertIsNone(variant.step(("Lex birth", 3, True), self.search))
        self.assertIn("1900", variant.prompt()[1])
        row = variant.step(("20", 2, True), self.search)
        self.assertEqual(row["queries"], ["Birds", "Lex birth"])
        self.assertTrue(row["correct"])
        self.assertEqual(row["support_count"], 2)

    def test_wording(self):
        from dataclasses import replace

        task = replace(
            self.task, question=self.task.question + " Give the integer only."
        )
        original, shorter = attempts([task], self.search, wording=True)
        self.assertEqual(original.prompt()[0], shorter.prompt()[0])
        self.assertEqual(
            original.prompt()[1].replace(" Give the integer only.", ""),
            shorter.prompt()[1],
        )
        for a in (original, shorter):
            self.assertIsNone(a.step(("SEARCH Lex", 2, True), self.search))
            self.assertEqual(a.step(("20", 1, True), self.search)["support_count"], 2)

    def test_termination(self):
        variant = Attempt(self.task, "closed")
        self.assertFalse(variant.step(("20", 48, False), self.search)["correct"])
        self.assertFalse(
            Attempt(self.task, "closed").step(("120", 3, True), self.search)["correct"]
        )

    def test_no_leaks(self):
        by_name = {a.condition: a for a in attempts([self.task], self.search)}
        self.assertFalse(by_name["closed"].docs)
        self.assertFalse(by_name["search"].docs)
        self.assertNotIn("1900", by_name["missing"].prompt()[1])
        self.assertNotIn("1920", by_name["changed"].prompt()[1])
        for key, ans in [("supplied", "20"), ("missing", "UNKNOWN"), ("changed", "25")]:
            self.assertTrue(by_name[key].step((ans, 2, True), self.search)["correct"])

    def test_replay(self):
        replay = next(iter(attempts([self.task], self.search, {"u": [0]})))
        self.assertEqual(replay.docs, self.search.docs[:1])
        self.assertNotIn("1900", replay.prompt()[1])

    def test_unique_clue(self):
        self.assertEqual(
            refine("Who wrote Birds?", "Birds", "Lex birth", ["Birds by Lex"]), "Lex"
        )
        ambiguous = "Lex editor birth"
        self.assertEqual(
            refine("Who wrote Birds?", "Birds", ambiguous, ["Birds editor Lex"]),
            ambiguous,
        )
        staged = {
            "uid": "u",
            "condition": "staged",
            "queries": ["Birds", "Lex"],
            "retrieved_ids": [0, 1],
        }
        first, second = refined_pairs([self.task], self.search, [staged])
        self.assertEqual(first.prompt(), second.prompt())
        with self.assertRaises(ValueError):
            list(
                refined_pairs(
                    [self.task], self.search, [dict(staged, retrieved_ids=[1])]
                )
            )

    def test_grouping_does_not_change_prompts(self):
        rows = list(attempts([self.task], self.search))
        original = {a.condition: a.prompt() for a in rows}
        self.assertEqual(
            original, {a.condition: a.prompt() for a in sorted(rows, key=group_key)}
        )

    def test_only_final(self):
        self.assertEqual(final_text("[THINK]20[/THINK]25"), "25")
        self.assertEqual(final_text("<think>20"), "")
        self.assertEqual(final_text("<think>20</think>25"), "25")

    def test_kernel_comparison(self):
        key = ("fiction", "supplied")
        win = {"correct": True, "answer": "20", "queries": []}
        loss = {"correct": False, "answer": "19", "queries": []}
        result = kernel_comparison(
            {key: {"a": win, "b": loss, "c": win}},
            {key: {"a": loss, "b": win}},
        )
        self.assertEqual(result["pairs"], 2)
        self.assertEqual(result["wins"], 1)
        self.assertEqual(result["losses"], 1)
        self.assertEqual(result["answers"], 2)

    def test_teacher_recovery(self):
        student, teacher = defaultdict(dict), defaultdict(dict)
        for key, outcome in (("closed", False), ("search", False), ("supplied", True)):
            student["fiction", key]["a"] = {"correct": outcome}
        teacher["fiction", "search"]["a"] = {"correct": True}
        teacher["fiction", "search"]["b"] = {"correct": True}
        output = StringIO()
        with redirect_stdout(output):
            paired({"student-direct-48": student, "teacher-direct-48": teacher})
        self.assertIn(
            "student solved 1 with supplied evidence and 0", output.getvalue()
        )


if __name__ == "__main__":
    unittest.main()
