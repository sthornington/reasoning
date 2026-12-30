"""Regression checks for paired work readouts, including negative and invalid controls."""

import unittest

import dense_logic_time as l
import dense_logic_time_report as r
from cognition import puzzles
from skills_probe import Case


class LogicTiming(unittest.TestCase):
    def test_candidates(self):
        qs = [Case(uid, k, p, a) for k, uid, p, a in puzzles(1771, 6) if k == "logic"]
        answers = [l.choice(q, q.answer.upper()) for q in qs]
        targets = r.keys(qs)
        self.assertEqual(len(targets), 12)
        self.assertEqual(r.summary(targets, answers)[:4], [12, 6, 0, 0])
        swapped = [answers[i ^ 1] for i in range(12)]
        self.assertEqual(r.summary(targets, swapped)[:3], [0, 0, 12])
        self.assertEqual(r.turns(targets, swapped, answers), (0, 12, 0, 0, 6, 0, 0))
        invalid = [-1] * 12
        self.assertEqual(r.summary(targets, invalid)[-2:], [12, 0])
        self.assertEqual(r.turns(targets, answers, invalid), (0, 0, 12, 0, 0, 6, 0))
        self.assertEqual(l.choice(qs[0], qs[0].answer + " and another"), -1)

    def test_horizons_and_exchange(self):
        prompts = [[1, 34], [1, 43, 34]]
        work = [[9] * 1000, [10] * 1301]
        self.assertEqual(
            l.branch(prompts, work, "165-other"),
            [prompts[0] + [10] * 165 + l.END, prompts[1] + [9] * 165 + l.END],
        )
        self.assertEqual(l.branch(prompts, work, "empty"), [q + l.END for q in prompts])
        self.assertEqual(
            l.branch(prompts, work, "replay"), l.branch(prompts, work, "741-own")
        )
        self.assertEqual(
            l.branch(prompts, work, "1509-own"),
            [q + x + l.END for q, x in zip(prompts, work, strict=True)],
        )
        self.assertEqual(len(work[0]), 1000)
        with self.assertRaises(ValueError):
            l.branch(prompts[:1], work[:1], "741-other")

    def test_truncate(self):
        self.assertEqual(l.prefix([4, 7, 35, 731, 744, 2]), ([4, 7], "closed"))
        self.assertEqual(l.prefix([8, 9, 2]), ([8, 9], "early"))
        seq = [6] * max(l.CAPS)
        self.assertEqual(l.prefix(seq), (seq, "limit"))
        with self.assertRaises(ValueError):
            l.prefix(seq[:-1])

    def test_middle_replay(self):
        data = {
            "answers": {k: [[0, 3, True] for _ in range(32)] for k in l.ARMS},
            "work": [[100, "closed"]] * 32,
            "seconds": {k: 1 for k in (*l.ARMS, "work")},
        }
        self.assertIs(l.validate(data), data)
        data["answers"]["replay"][0][1] += 1
        with self.assertRaises(ValueError):
            l.validate(data)
        data["answers"]["replay"][0][1] -= 1
        data["work"][0] = [50, "limit"]
        with self.assertRaises(ValueError):
            l.validate(data)

    def test_tie(self):
        self.assertEqual(
            r.summary([[1, 3, 3, 2], [3, 1, 3, 3]], [2, 2]), [0, 0, 0, 2, "1.25", 0, 1]
        )
