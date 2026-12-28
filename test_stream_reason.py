"""Verify complete-pair scoring and the inference controls."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import stream_reason as r


class Reasoning(unittest.TestCase):
    def test_coverage(self):
        import campaign

        cases = r.questions()
        self.assertEqual(len(cases), 28)
        self.assertEqual(
            cases, [q for i, q in enumerate(r.r.panel()[0]) if i % 16 in (0, 1, 8, 9)]
        )
        plan = list(campaign.plan())
        positions = {v.key: i for i, v in enumerate(plan)}
        self.assertEqual(len(plan), len(positions))
        for role in r.tr.SIZES:
            jobs = list(r.jobs(role))
            self.assertEqual(len(jobs), 6)
            for j in jobs:
                self.assertIn(r.sp.marker(role), j.requires)
                self.assertLess(positions["stream-pairing-" + role], positions[j.key])
                self.assertLess(positions["work-repeat-teacher"], positions[j.key])

    def test_generation(self):
        cases = r.questions()
        replies = [(q.answer, 6, True) for q in cases]
        replies[0] = (cases[0].answer, 768, False)
        replies[2] = ("?", 8, True)
        model = SimpleNamespace(generate=lambda prompts, n: replies)
        with (
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.max_memory_allocated", return_value=2028),
        ):
            data = r.generate(model, [None] * 28)
        correct, pairs, timeouts, _ = r.scores(data)
        self.assertEqual((correct, len(pairs), timeouts), (26, 12, 1))
        self.assertEqual(data["rows"][0]["pred"], "")
        data["rows"][0]["length"] = 1
        self.assertRaises(ValueError, r.scores, data)
        data["rows"][0]["length"] = 768
        data["rows"][3]["correct"] = False
        self.assertRaises(ValueError, r.scores, data)
