from unittest import TestCase
from unittest.mock import patch

import rule_transfer_fork as f
from test_rule_transfer_stop import FakeClient


class Fork(TestCase):
    def test_follow_eligible_searches_only(self):
        a = {
            1: ("facts", "cutoff"),
            2: ("facts", "cutoff"),
            3: ("facts", "solved"),
            4: ("web", "cutoff"),
            5: ("facts", "solved"),
        }
        b = {**a, 1: ("facts", "solved"), 2: ("facts", "later"), 3: ("facts", "source")}
        self.assertEqual(
            f.route_counts(a, b, {1, 2, 3, 4}, {1, 2, 4, 5}, "facts"),
            [3, 2, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1],
        )
        self.assertRaises(ValueError, f.route_counts, a, b, {2, 3, 4}, {1}, "facts")

    def test_treatment_and_reuse(self):
        prompts = [
            ("rules", q)
            for q in ("short", "long", "early", "shared", "fresh", "closed")
        ]
        ids = {p: [1, 17, i + 70, 34] for i, p in enumerate(prompts)}
        opening = prompts[:3] + [prompts[-1]]
        work = [52] * 741
        client = FakeClient(
            [
                [35, 48, 2],
                work + [60] * 27,
                [2],
                [52] * 740 + [35, 87, 2],
                [35, 89, 2],
                [50, 2],
                [35, 90, 91, 2],
            ]
        )
        tape = f.Tape()
        with patch.object(f.e.pr, "cached", return_value={f.s.MODE: ids, "direct": {}}):
            first = f.Record(client, 4, tape)
            second = f.Branch(client, 4, tape)
            prior = first.generate(opening, 768)
            previous = first.generate([prompts[3]], 768)
            now = second.generate(opening, 768)
            later = second.generate(prompts[3:5], 768)
        self.assertEqual(tape.forked, [False, True, False, False])
        self.assertEqual(prior[0], now[0])
        self.assertEqual(prior[1], ("", 768, False))
        self.assertEqual(now[1], ("reply", 745, True))
        self.assertEqual(prior[2:], now[2:])
        self.assertEqual(previous, [later[0]])
        self.assertEqual(later[1], ("reply", 3, True))
        self.assertEqual(client.batches[2], ([ids[prompts[1]] + work + f.r.END], 24))
        self.assertEqual(client.batches[3], ([ids[prompts[4]]], 768))
        self.assertEqual(len(client.batches), 4)

    def test_invalid_replays(self):
        a = {"uid": "x", "actions": [["facts", "old", 758], ["answer", "a", 8]]}
        b = {"uid": "x", "actions": [["facts", "old", 750], ["answer", "z", 9]]}
        self.assertRaises(ValueError, f.validate_rows, [a], [b], [True])
        b["actions"][0][1] = "new"
        self.assertRaises(ValueError, f.validate_rows, [a], [b], [False])
        f.validate_rows([a], [b], [True])
        a["actions"][0][2] = 741
        self.assertRaises(ValueError, f.validate_rows, [a], [b], [True])
        f.validate_rows([a], [a], [False])

    def test_deadline_changes_only_an_open_reply(self):
        tape = f.Tape()
        tape.add("a", [35] + [55] * 767)
        tape.add("b", [54] * 740 + [2])
        tape.add("c", [54] * 741 + [2])
        self.assertEqual(tape.prompts, {"a": None, "b": None, "c": [54] * 741})
        self.assertRaises(ValueError, tape.add, "a", [2])
