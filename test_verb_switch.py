import unittest
from unittest.mock import patch

import campaign
import verb_switch as s


class SwitchTest(unittest.TestCase):
    def test_reply_uses_all_tokens(self):
        tokens, reply = s.parse("123,2, 2 123 1 2046414354")
        self.assertEqual(tokens, (123, 2))
        self.assertEqual(reply, ("FACT", 2, True))
        self.assertRaises(ValueError, s.parse, "123,2, 2 123 0 -")
        self.assertRaises(ValueError, s.parse, "123,2, 2 121 1 -")
        self.assertRaises(ValueError, s.parse, "123,2,3, 3 123 0 -")
        self.assertRaises(ValueError, s.parse, "123,3, 2 123 0 -")
        self.assertEqual(s.parse("5," * 24 + " 24 5 0 -")[1], ("", 24, False))

    def test_whole_turn_switches_only_after_all_batches(self):
        class Client:
            def __init__(self):
                self.modes = []

            def complete(self, group, mode):
                self.modes.append(mode)
                return [((2,), ("", 1, True))] * len(group), 0

        for mode in s.MODES:
            client = Client()
            trial = s.Trial(client, mode)
            trial.generate(range(25), 24)
            trial.generate(range(4), 24)
            trial.generate(range(3), 24)
            self.assertEqual(client.modes, [mode[0]] * 3 + [mode[1]] * 2)
            self.assertRaises(ValueError, trial.generate, range(1), 24)

    def test_replay_requires_every_token(self):
        def fake(_, mode):
            return (
                {"test": {"rows": [1]}},
                {"first": [[mode[0]]], "second": [[mode[0]]]},
            )

        with patch.object(s, "trial", side_effect=fake):
            self.assertEqual(set(s.compare(None)), set(s.MODES))
        trials = [fake(None, k) for k in (*s.MODES, "00")]
        trials[-1][1]["first"][0] = [2]
        with patch.object(s, "trial", side_effect=trials):
            self.assertRaises(ValueError, s.compare, None)

    def test_does_not_use_reference_outcomes_during_search(self):
        jobs = list(campaign.plan())
        for n in s.r.vote.slots.SIZES:
            task = s.job(n)
            self.assertEqual(jobs.count(task), 1)
            for key in s.keys(n):
                self.assertIn(s.c.marker(key, "direct"), task.requires)
                (direct,) = s.c.jobs("direct", [key])
                self.assertLess(jobs.index(direct), jobs.index(task))

    def test_controls_reuse_the_original_file_and_distinct_reloaded_edits(self):
        jobs = list(campaign.plan())
        for n in s.r.vote.slots.SIZES:
            original = s.job(n)
            for arm in ("pooled", "reversed"):
                control = s.job(n, arm)
                self.assertNotEqual(control.marker, original.marker)
                self.assertEqual(control.command[-1], arm)
                self.assertEqual(jobs.count(control), 1)
                self.assertEqual(s.keys(n)[0], s.keys(n, arm)[0])
                self.assertIn(s.c.marker(s.r.key(n, arm), "direct"), control.requires)
                self.assertNotIn(
                    s.c.marker(s.r.key(n, "matched"), "direct"), control.requires
                )

    def test_wrong_first_source_is_never_a_completed_two_call_search(self):
        import verb_switch_report as r

        cases = {
            "first": [
                {
                    "uid": "a",
                    "name": "x",
                    "month": "m",
                    "condition": "other",
                    "above": True,
                    "need": "both",
                }
            ]
        }
        uid = {("first", "x", "other", True)}
        doc = {"first": {"rows": [{"uid": "a", "actions": [["web", "m", 3]]}]}}
        result = r.by_source(cases, set(), uid, doc, set())
        self.assertEqual(result["both"], [1, 0, 0, 0, 0, 1, 0, 1])
        self.assertRaises(ValueError, r.by_source, cases, set(), uid, doc, uid)
        doc["first"]["rows"][0]["actions"][0] = ["facts", "x", 3]
        self.assertEqual(
            r.by_source(cases, set(), uid, doc, uid)["both"], [1, 1, 1, 0, 0, 1, 1, 0]
        )
