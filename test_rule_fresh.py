import unittest

import campaign
import rule_fresh as f


class RuleTransfer(unittest.TestCase):
    def test_training_disjoint_including_renamed_prompts(self):
        questions, _ = f.fresh.panel()
        training = [[[("uid", "example", "answer", "correct", "rotated")]]]
        self.assertEqual(f.disjoint(training, questions), f.digest(["example"]))
        training.append([[("renamed", questions[-1].prompt, "answer", "a", "b")]])
        with self.assertRaises(ValueError):
            f.disjoint(training, questions)

    def test_shared_questions_and_teacher_with_separate_files(self):
        tasks = list(campaign.plan())
        base = f.marker(f.r.BASE)
        self.assertEqual(f.marker("teacher"), f.fresh.marker("teacher"))
        self.assertNotIn(f.work.PILOT, f.FILES)
        self.assertEqual(
            len(set(f.FILES)),
            6
            + len(f.r.REUSE)
            + len(f.r.NULL)
            + len(f.r.rm.SUBSET)
            + len(f.r.rm.REPAIR),
        )
        self.assertTrue(set(f.r.REUSE) | set(f.r.NULL) <= set(f.FILES))
        for k, job in zip(f.FILES, f.jobs(), strict=True):
            self.assertEqual(tasks.count(job), 1)
            self.assertIn(f.fresh.INPUTS, job.requires)
            self.assertIn(f.marker("teacher"), job.requires)
            if k != f.r.BASE:
                self.assertIn(base, job.requires)
                self.assertIn(f.fit.marker(k), job.requires)
            self.assertTrue(
                all(
                    d.exists() or any(x.marker == d for x in tasks[: tasks.index(job)])
                    for d in job.requires
                )
            )
