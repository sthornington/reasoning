"""Channel identity, signed integer scales, matched controls and deployment wiring."""

import tempfile
import unittest
from pathlib import Path

import torch

import campaign
import capacity_live as live
import channel_transfer as t


class Transfer(unittest.TestCase):
    def test_search_breakdown_keeps_first_arguments_and_repeated_actions(self):
        q = {
            "name": "A",
            "month": "M",
            "above": False,
            "condition": "card",
            "need": "web",
        }
        questions = [
            {**q, "uid": "1"},
            {**q, "above": True, "uid": "2"},
            {**q, "uid": "3", "condition": "reading", "need": "read"},
        ]
        call = ["web", "M", 4]
        logs = [
            {"uid": "1", "actions": [call, call]},
            {"uid": "2", "actions": [["web", "wrong", 3]]},
            {"uid": "3", "actions": [call]},
        ]
        args = ({"second": questions}, {"second": {"rows": logs}})
        counts, months, stages = t.action_paths(*args, set(), set())
        self.assertEqual(counts, [2, 1, 1, 1])
        self.assertEqual(stages, [1, 0, 0, 1, 0, 0, 0])
        self.assertEqual(len(months), 3)
        self.assertRaises(
            ValueError, t.action_paths, *args, {("second", "A", "card", True)}, set()
        )
        self.assertRaises(
            ValueError,
            t.action_paths,
            *args,
            set(),
            {("second", "A", "reading", False)},
        )
        logs[1]["uid"] = "1"
        self.assertRaises(ValueError, t.action_paths, *args, set(), set())

    def test_bootstrap_keeps_offsetting_changes_in_the_same_month(self):
        scores = t.compare_paths({1, 2}, {1, 3}, {1: "a", 2: "b", 3: "b"})
        self.assertEqual(scores, [1, 1, 1, 0, 0, 0, "+0 to +0"])
        self.assertRaises(ValueError, t.compare_paths, {1}, {2}, {1: "a"})

    def test_repeating_a_lookup_is_distinct_from_ignoring_the_final_record(self):
        a, b, stop = ["facts", "A"], ["web", "M"], ["answer", "verdict"]
        required = [a, b]
        for actions, state in [
            ([b], "first"),
            ([a, a, stop], "repeat"),
            ([a, stop], "second"),
            ([a, b, b], "extra"),
            ([a, b, ["cutoff", ""]], "invalid"),
            ([a, b, stop], "answer"),
        ]:
            self.assertEqual(t.outcome(required, actions, False), state)
        self.assertEqual(t.outcome(required, [a, b, stop], True), "win")
        self.assertRaises(ValueError, t.outcome, required, [a, b, b], True)
        self.assertRaises(ValueError, t.outcome, required, [a, b], False)

    def test_catalog_and_direction_remain_distinct(self):
        a, b = ("A", "card", True), ("A", "card", False)
        v = {"reading": {a}, "pairs": {a[:2]}}
        s, p, r = t.combined(
            {
                "first": {**v, "tools": {a, b}},
                "second": {**v, "minimal": {a, b}},
            }
        )
        self.assertEqual((len(s), len(p), len(r)), (4, 2, 2))
        self.assertIn(("first", *b), s)
        self.assertIn(("second", *b), s)

    def test_steps_syntax_and_complete_routes_are_distinct(self):
        from capacity_report import coordinate_diagnostics
        from skills_probe import Case

        questions, rows = [], []
        for i, (preds, valid) in enumerate(
            [((25, 26), True), ((21, 22), True), ((25, 25), True), ((25, 26), False)]
        ):
            for k in range(2):
                text = (
                    "Trace the drone's route starting at (x,y)=(20,50). "
                    "Right increases x and up increases y. Move up 2, right 4. "
                    f"Finally go right {k + 1}. What is the final x coordinate? Return an integer."
                )
                q = Case(f"a{i}-{k}", "grid", text, str(25 + k))
                questions.append(q)
                rows.append(
                    {
                        "uid": q.uid,
                        "domain": q.domain,
                        "done": valid,
                        "pred": str(preds[k]),
                        "correct": valid and preds[k] == 25 + k,
                    }
                )
        self.assertEqual(coordinate_diagnostics(questions, rows), [4, 4, 3, 2, 1, 1])
        self.assertRaises(ValueError, coordinate_diagnostics, questions, rows[::-1])

    def fixture(self):
        levels = torch.zeros((1, 6), dtype=torch.int8)
        step = torch.tensor([[1.0, -2.0, 3.0, 4.0, 5.0, 6.0]])
        changed = torch.tensor([[1, -2, 1, -1, 2, 1]], dtype=torch.int8)
        target = torch.tensor([[0, 0, -4, 2, 0, -1]], dtype=torch.int8)
        other = torch.tensor([[3.0, -1.0, 5.0, 6.0, 0.0, -2.0]])
        return [
            (levels, step),
            (changed, step.clone()),
            (target, other),
            list(range(6)),
            [1, 0, 2, 4, 3, 7],
            t.SEED,
        ]

    def test_repacking_changes_step_sign_and_position(self):
        args = self.fixture()
        edits, stats = t.remap(*args)
        self.assertEqual(
            [stats[x] for x in ("donor", "shared", "kept", "moved", "reversed")],
            [6, 5, 2, 2, 2],
        )
        self.assertEqual(stats["energy"], 37)
        self.assertEqual(stats["donor_energy"], 17)
        self.assertEqual(stats["aligned"], 25)
        self.assertEqual(stats["codes"], -25)
        self.assertEqual(edits["aligned"].tolist(), [[2, -1, -4, 2, 0, -1]])
        self.assertEqual(edits["codes"].tolist(), [[-2, 1, -4, 2, 0, -1]])
        self.assertTrue(torch.equal(edits["shuffle"], t.remap(*args)[0]["shuffle"]))
        for variant in edits.values():
            self.assertTrue(
                torch.equal(
                    (variant - args[2][0]).abs(), torch.tensor([[2, 1, 0, 0, 0, 0]])
                )
            )
        self.assertEqual(args[2][0].tolist(), [[0, 0, -4, 2, 0, -1]])
        self.assertEqual(t.summary({"0": stats})[:5], [6, 5, 2, 2, 2])

    def test_reject_ambiguous_missing_or_changed_channels(self):
        for i in range(5):
            args = self.fixture()
            if i == 0:
                args[4][1] = args[4][0]
            elif i == 1:
                args[1][1][0, 0] *= -1
            elif i == 2:
                args[4] = list(range(6, 12))
            elif i == 3:
                args[1][0][0, 0] = 3
            else:
                args[2][1][0, 0] = float("nan")
            self.assertRaises(ValueError, t.remap, *args)

    def test_only_expected_bytes_change(self):
        with tempfile.TemporaryDirectory() as directory:
            src, dest = [Path(directory) / v for v in ("src", "dst")]
            src.write_bytes(b"abcdefghijk")
            sha = t.write_file(src, dest, {9: b"KL", 2: b"123", 0: b"X"})
            self.assertEqual(dest.read_bytes(), b"Xb123fghiKL")
            self.assertEqual(sha, t.m.checksum(dest))
            self.assertEqual(src.read_bytes(), b"abcdefghijk")
            for changes in ({3: b"xx", 4: b"y"}, {-1: b"a"}, {10: b"xx"}, {}):
                self.assertRaises(ValueError, t.write_file, src, dest, changes)
                self.assertEqual(dest.read_bytes(), b"Xb123fghiKL")
            self.assertRaises(ValueError, t.write_file, src, src, {1: b"a"})

    def test_complete_campaign(self):
        work = list(campaign.plan())
        self.assertEqual(len(work), len({v.marker for v in work}))
        self.assertEqual(work.count(t.job()), 1)
        self.assertEqual(len(t.m.TRANSFER), 8)
        for panel in live.PANELS:
            for job in live.jobs(panel, t.m.TRANSFER):
                self.assertIn(t.DONE, job.requires)
                self.assertGreater(work.index(job), work.index(t.job()))
