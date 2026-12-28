"""Check conditional layer choices against brute-force forward interventions."""

import unittest

import torch

import campaign
import capacity_lessons as lesson
import capacity_live as live
import capacity_report as report
from test_capacity_mix import Body, matrices


class ReplySelection(unittest.TestCase):
    def test_intervals_keep_reversed_instructions_and_all_tasks_together(self):
        # Losing and gaining equal amounts within the same family has no variance.
        self.assertEqual(
            report.paired_loss([2.0] * 60, [1.0, 3.0] * 30),
            [30, "+0.0000", "+0.0000 to +0.0000"],
        )
        self.assertEqual(
            report.paired_loss([2.0] * 60, [0.0] * 12 + [3.0] * 24 + [2.0] * 24),
            [12, "+0.0000", "+0.0000 to +0.0000"],
        )
        self.assertRaises(ValueError, report.paired_loss, [0.0] * 59, [1.0] * 60)

    def test_reply_cost_includes_the_stop_without_overweighting_long_answers(self):
        logits = torch.tensor([[0.0, 2.0], [1.0, -1.0], [0.0, 3.0]])
        labels = torch.tensor([1, 1, 0])
        expected = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
        result = lesson.measure(torch.nn.Identity(), logits, labels, (1, 2))
        self.assertEqual(
            result["all"], [float(expected[0]), float(expected[1:].mean())]
        )
        self.assertEqual(result["first"], expected[:2].tolist())
        self.assertRaises(
            ValueError, lesson.measure, torch.nn.Identity(), logits, labels, (1,)
        )

    def test_replayed_decisions_are_from_the_chosen_prefix(self):
        with torch.random.fork_rng(), torch.no_grad():
            torch.manual_seed(48)
            body = Body(7)
            wide, narrow = matrices(body), matrices(Body(4))
            head = torch.nn.Linear(4, 5, bias=False)
            seq = torch.randn(3, 4, 4)
            batch = (
                seq,
                (torch.arange(3).repeat_interleave(2), torch.tensor([1, 2] * 3)),
            )
            labels, lengths = torch.tensor([2, 4, 1, 0, 3, 2]), (2, 2, 2)
            baseline = lesson.x.forward(body, batch)
            scores = lesson.scan(body, head, (batch, labels, lengths), wide, narrow)
            self.assertTrue(torch.equal(lesson.x.forward(body, batch), baseline))
            plans = lesson.plans(scores, count=4)
            self.assertEqual(set(plans), set(lesson.m.LESSON))
            for mode, chosen in (("sequence", plans[lesson.SEQ]), ("single", [])):
                for i in range(4):
                    for k, layer in enumerate(body.layers):
                        cut = k == i or (k // 2 > i // 2 and chosen and k not in chosen)
                        lesson.t.core.assign(layer, (narrow if cut else wide)[k])
                    direct = lesson.measure(
                        head, lesson.x.forward(body, batch), labels, lengths
                    )
                    self.assertEqual(direct, scores[mode][str(i)])
            self.assertEqual(scores["sequence"]["3"], scores["single"]["3"])
            self.assertNotEqual(scores["sequence"]["0"], scores["single"]["0"])

    def test_deployment_locks_teacher_train_and_physical_endpoints(self):
        jobs = list(campaign.plan())
        build = lesson.job()
        self.assertEqual(jobs.count(build), 1)
        self.assertIn(lesson.cross.DONE, build.requires)
        self.assertEqual(len(build.requires), 2)
        for dep in build.requires:
            self.assertIn(dep, [j.marker for j in jobs[: jobs.index(build)]])
        for task in live.PANELS:
            for j in live.jobs(task, lesson.m.LESSON):
                self.assertEqual(jobs.count(j), 1)
                self.assertGreater(jobs.index(j), jobs.index(build))
                self.assertIn(lesson.DONE, j.requires)
