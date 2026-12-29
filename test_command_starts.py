"""Distinguish a broken start from a real command with an incorrect argument."""

import unittest

import command_starts as c


class WebStarts(unittest.TestCase):
    def test_classify_only_reproduced_lost_requests(self):
        month = next(iter(c.g.book.MONTHS.values()))
        cases = [
            {
                "uid": i,
                "name": str(i),
                "condition": "card",
                "above": True,
                "month": month,
            }
            for i in range(5)
        ]
        prior = [{"uid": i, "actions": [["invalid", "", 3]]} for i in range(5)]
        texts = ["WEB" + month, "WEB " + month + " extra", "WEB", "WEB", "WEB"]
        replay = [
            {"uid": i, "tokens": [1, 3, 2], "text": t, "done": True}
            for i, t in enumerate(texts)
        ]
        replay[3]["tokens"] = [1, 2]
        lost = {(str(i), "card", True) for i in range(4)}
        self.assertEqual(c.lost_calls(cases, prior, replay, lost), [4, 4, 3, 1, 1, 1])
        self.assertRaises(ValueError, c.lost_calls, cases, prior, replay[::-1], lost)
        self.assertRaises(
            ValueError,
            c.lost_calls,
            cases,
            prior,
            replay,
            lost | {("unknown", "card", True)},
        )

    def test_correct_prefix_does_not_count_as_a_valid_command(self):
        month, other = list(dict.fromkeys(c.g.book.MONTHS.values()))[:2]
        cases = [{"uid": "one", "month": month, "condition": "card"}]
        prior = [{"uid": "one", "actions": [["invalid", "", 4]]}]
        for first, second, expected in [(month, other, 1), (other, month, 0)]:
            row = {
                "uid": "one",
                "text": f"WEB {first} {second}",
                "tokens": [*c.cc.VERB, 42, 2],
                "done": True,
            }
            stats = c.check([row], prior, cases)
            self.assertEqual(
                (
                    stats["extra"],
                    stats["extra_right"],
                    stats["correct"],
                    stats["identical"],
                ),
                (1, expected, 0, 1),
            )

    def test_missing_space_is_still_invalid(self):
        month = next(iter(c.g.book.MONTHS.values()))
        cases = [{"uid": "one", "month": month, "condition": "card"}]
        prior = [{"uid": "one", "actions": [["invalid", "", 4]]}]
        for text, right in [("WEB" + month, 1), ("WEB" + month + " extra", 0)]:
            rec = [
                {
                    "uid": "one",
                    "tokens": [*c.cc.VERB, 42, 2],
                    "done": True,
                    "text": text,
                }
            ]
            score = c.check(rec, prior, cases)
            self.assertEqual(score["joined_right"], right)
            self.assertEqual(score["identical"], 1)
            self.assertEqual(score["correct"], 0)

    def test_web_argument_errors(self):
        for text, problem in [
            ("WEB 2020-04", "correct"),
            ("WEB 2020-02", "wrong"),
            ("WEB 2021-02", "unknown"),
            ("WEB 2021-13", "format"),
            ("WEB 2021-2", "format"),
            ("WEB", "bare"),
            ("WEB 2020-04 extra", "extra"),
            ("What?", "other"),
            ("", "other"),
        ]:
            self.assertEqual(
                c.issue(text, True, "2020-04", {"2020-04", "2020-02"}), problem
            )
        self.assertEqual(c.issue("", False, "month", []), "cutoff")

    def test_traced_lengths_include_eos(self):
        month = next(iter(c.g.book.MONTHS.values()))
        cases = [{"uid": "one", "month": month, "condition": "card"}]
        previous = [{"uid": "one", "actions": [["web", month, 3]]}]
        record = [
            {
                "uid": "one",
                "tokens": [c.w.WEB[0], 4, 2],
                "done": True,
                "text": "WEB " + month,
            }
        ]
        stats = c.check(record, previous, cases)
        self.assertEqual((stats["identical"], stats["W"], stats["correct"]), (1, 1, 1))
        previous[0]["actions"][0][-1] = 4
        self.assertEqual(c.check(record, previous, cases)["identical"], 0)
        record[0]["tokens"].pop()
        self.assertRaises(ValueError, c.check, record, previous, cases)

    def test_deployment_is_a_prerequisite(self):
        self.assertEqual(len(list(c.jobs())), 9)
        for job in c.jobs():
            k = job.command[-1]
            self.assertIn(c.g.marker(k, c.MODE), job.requires)
            self.assertEqual(job.marker, c.marker(k))
