"""Check end-to-end command selection, protection constraints and causal rollbacks."""

import copy
import unittest

import request_stop as r


def sample(cost):
    return [
        [cost, cost, True, True] + ([cost, True, False] if i % 4 >= 2 else [])
        for i in range(48)
    ]


class Stop(unittest.TestCase):
    def test_follow_the_same_repeated_requests(self):
        qs = [
            {
                "uid": i,
                "name": i,
                "condition": "mismatch",
                "above": True,
                "month": "May",
            }
            for i in range(7)
        ]
        keys = [(q["name"], "mismatch", True) for q in qs]
        web = ("web", "May", 1)
        reply = ("answer", "text", 1)
        second = [web, reply, reply, web, ("web", "June", 1), web, web]
        rows = [{"uid": i, "actions": [web, step]} for i, step in enumerate(second)]
        score = {"first": set(keys) - {keys[3]}, "minimal": {keys[1]}}
        end = r.transitions(qs, rows, score)
        start = dict(zip(keys, ["repeat"] * 5 + ["done", "opening"], strict=True))
        self.assertEqual(r.repeated_changes(start, end), [5, 1, 1, 1, 1, 1, 2, 1])
        self.assertRaises(ValueError, r.transitions, qs, rows[::-1], score)
        self.assertRaises(ValueError, r.repeated_changes, start, {})

    def test_protect_before_after_and_month(self):
        start = sample(1)
        start[3][3] = False
        before = sample(0.1)
        before[2][3] = False
        after = sample(0.05)
        after[1][3] = False
        month = sample(0.07)
        month[3][3] = False
        month[3][5] = False
        choices = [before, after, month, copy.deepcopy(start)]
        self.assertEqual(r.select(start, choices), 0)
        self.assertEqual(r.select(start, choices + [sample(0.8), sample(0.9)]), 5)
        self.assertEqual(r.sequences(start, sample(1)), [12, 12, 12, 0, 11, 12, 11, 1])
        self.assertEqual(r.sequences(after, start), [12, 12, 12, 0, 12, 11, 11, 0])
        self.assertRaises(ValueError, r.select, start, [sample(0.3)[:47]])

    def test_pairs_require_same_question(self):
        panel = sample(0.7)
        panel[0][3] = False
        panel[6][3] = False
        self.assertEqual(r.sequences(panel, sample(1)), [11, 11, 10, 2, 12, 12, 12, 0])
        self.assertEqual(r.stages(sample(1), panel, False), [1, 1, 0, 1, 0])
        panel[3][3] = panel[1][3] = False
        self.assertEqual(r.stages(sample(1), panel, True), [0, 0, 1, 1, 0])
        self.assertEqual(r.stages(panel, sample(1), True), [0, 0, 0, 0, 1])

    def test_queue(self):
        import campaign

        jobs = list(campaign.plan())
        pos = {j.marker: i for i, j in enumerate(jobs)}
        by_key = {j.key: i for i, j in enumerate(jobs)}
        for guide in r.ARMS:
            job = r.job(guide)
            i = pos[job.marker]
            self.assertEqual(job, jobs[i])
            for dependency in job.requires:
                self.assertLess(pos[dependency], i)
            for key in r.keys(guide):
                self.assertEqual(r.t.receipt(key), job.marker)
                for label in (
                    "independent-direct",
                    "independent-deliberating",
                    "state-tool-direct",
                    "work-repeat",
                    "layer-reserve",
                ):
                    self.assertLess(i, by_key[label + "-" + key])
