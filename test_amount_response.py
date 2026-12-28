"""Controls for scoring arithmetic changes separately from absolute answers."""

import re
import unittest

import amount_response as a
import state_completion as c


class AmountResponse(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"uid": q.uid, "pred": q.answer, "done": True, "n": 3} for q in a.panel()
        ]

    def test_quantities_and_coverage(self):
        a.verify()
        qs = a.panel()
        self.assertEqual(qs, a.panel())
        self.assertEqual(len({q.prompt for q in qs}), 128)
        amounts = {}
        for q in qs:
            p, size, *costs = map(int, re.findall(r"\d+", q.prompt))
            self.assertIn(len(costs), (5, 7))
            self.assertGreater(min(p, size, *costs), 0)
            self.assertEqual(p * size - sum(costs), int(q.answer))
            amounts[q.uid] = int(q.answer)
        changes = []
        for i in range(16):
            base, unit, late, early, packs, size, cancel, offset = (
                amounts[f"{i}-{key}"] for key in a.CHANGES
            )
            self.assertEqual(
                (base - unit, early - late, cancel, offset), (1, 0, base, base)
            )
            self.assertGreater((packs - base) * (size - base), 0)
            changes.append(base - late)
        self.assertCountEqual(changes, [2, -2, 3, -3, 5, -5, 7, -7] * 2)

    def test_constant_error_and_constant_answer(self):
        perfect = a.score(self.rows)
        self.assertEqual(len(perfect["whole"]), 16)
        self.assertEqual(len(perfect["correct"]), 128)
        for row in self.rows:
            row["pred"] = str(int(row["pred"]) + 100)
        shifted = a.score(self.rows)
        self.assertFalse(shifted["correct"] or shifted["whole"])
        for numeric, change, both in shifted["metrics"].values():
            self.assertEqual((len(numeric), len(change), len(both)), (16, 16, 0))
        for row in self.rows:
            row["pred"] = "0"
        fixed = a.score(self.rows)
        self.assertEqual(
            [k for k, (_, change, _) in fixed["metrics"].items() if change],
            ["cancel", "offset"],
        )

    def test_missing_answers_and_alignment(self):
        self.assertRaises(ValueError, a.score, self.rows[:-1])
        self.assertRaises(ValueError, a.score, self.rows[::-1])
        row = next(r for r in self.rows if r["uid"] == "3-base")
        row.update(done=False)
        self.assertRaises(ValueError, a.score, self.rows)
        for done, text in [(False, ""), (True, "not a number")]:
            row.update(done=done, pred=text)
            result = a.score(self.rows)
            self.assertEqual(len(result["whole"]), 15)
            for metrics in result["metrics"].values():
                self.assertEqual(tuple(map(len, metrics)), (15, 15, 15))

    def test_requires_matching_transfer_file(self):
        start, *runs = a.jobs()
        self.assertEqual(start.marker, a.INPUTS)
        for k, job in zip(a.ARMS, runs, strict=True):
            self.assertEqual(job.marker, a.marker(k))
            if k in a.z.route.hybrid.FILES:
                self.assertEqual(job.requires, (a.INPUTS, a.z.route.hybrid.DONE))
                self.assertIsNotNone(a.z.route.executable(k))
            else:
                self.assertEqual(job.requires, (a.INPUTS, a.v.marker(k)))

    def test_exact_change_keeps_sign_and_excludes_unfinished(self):
        rows = [
            (t, 1, i != 7)
            for i, t in enumerate(["9", "8", "2", "1", "1", "2", "9", "8", "2", "2"])
        ]
        self.assertEqual(c.number_changes(rows, ["9", "8"] * 5, range(5)), (4, 3, 2, 1))
