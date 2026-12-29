"""Keep the paired and causal replays tied to the same individual decisions."""

import unittest
from types import SimpleNamespace

import campaign
import channel_finish as f
import rule_contrast as c
import rule_end as e


class Replays(unittest.TestCase):
    def test_crossed_completion_counts_first_token_and_first_stop(self):
        def complete(ids, n_predict, cache_prompt):
            self.assertFalse(cache_prompt)
            self.assertEqual(n_predict, 23)
            self.assertEqual(ids, [[12, 90], [8, 0]])
            return [{"tokens": [2], "tokens_predicted": 1}] * len(ids)

        def decode(reply, budget):
            self.assertEqual(budget, 24)
            self.assertEqual(len(reply["tokens"]), reply["tokens_predicted"])
            return (
                "Bob" if reply["tokens"][0] == 90 else "",
                len(reply["tokens"]) - 1,
                True,
            )

        client = SimpleNamespace(complete=complete, decode=decode, slots=4)
        qs = [SimpleNamespace(answer="Bob")] * 3
        replies = e.generate(client, [[12], [7], [8]], qs, [90, 2, 0])
        self.assertEqual([v[2] for v in replies], ["correct", "wrong", "wrong"])
        self.assertRaises(ValueError, e.finish, 2, {})
        self.assertEqual(e.classify("Bob and Ann", True, "Bob"), "extra")
        self.assertEqual(e.classify("Bob", False, "Bob"), "timeout")
        self.assertEqual(len(e.pairs(["correct", "wrong"] * 72)), 0)

    def test_name_alignment_preserves_the_interaction(self):
        ids = [[2, 3, 0, 1], [3, 2, 0, 1], [3, 2, 0, 1], [2, 3, 0, 1]]
        effects = [2, -1, 4, -5]
        scores = [
            [10 * j + (1, -1, -1, 1)[i] * effects[j] + (i & 1) * 4 for j in order]
            for i, order in enumerate(ids)
        ]
        joint = c.combine(ids, scores, c.CONTRASTS["Joint"])
        self.assertEqual(joint[0], [4, -5, 2, -1])
        self.assertEqual(joint[1], [5, -4, -2, 1])
        self.assertEqual(joint[0], joint[3])
        ids[-1][-1] = 7
        self.assertRaises(ValueError, c.combine, ids, scores, c.CONTRASTS["Rule"])

    def test_match_free_tool_reply_to_pair_not_adjacent_prompt(self):
        targets = [
            {"gold": v}
            for v in ["YES"] * 12 + ["FACT A"] * 12 + ["WEB B"] * 12 + ["C"] * 24
        ]
        correct = [True] * 60
        answers = [(v["gold"], 3, True) for v in targets]
        margins = [1.0] * 60
        margins[12] = -1.0
        answers[25] = ("WEB C", 3, True)
        answers[14] = ("", 24, False)
        correct[25] = correct[14] = False
        self.assertEqual(
            f.compare(margins, correct, answers, targets),
            [29, 28, 27, 2, 1, 11, 11, 10, 10, 9],
        )
        self.assertRaises(ValueError, f.paired, correct[:-1])
        answers[15] = ("WEB B", 3, True)
        self.assertRaises(ValueError, f.compare, margins, correct, answers, targets)

    def test_dependencies_are_in_order(self):
        jobs = list(campaign.plan())
        end = e.job()
        for b in e.m.PANELS.values():
            for k in e.FILES:
                self.assertIn(b.marker(k, 24), end.requires)
                self.assertLess(jobs.index(b.job(k, 24)), jobs.index(end))
        for n in f.vote.slots.SIZES:
            keys = [f.vote.sources(n)[0]] + [
                f.vote.key(n, key) for key in f.vote.METHODS
            ]
            for job in f.replay.jobs(keys):
                self.assertEqual(jobs.count(job), 1)
                for p in job.requires:
                    self.assertLess(
                        next(i for i, x in enumerate(jobs) if x.marker == p),
                        jobs.index(job),
                    )
