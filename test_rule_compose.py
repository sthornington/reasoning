"""Verify disjoint composition, grouping, and the observation of exact losses."""

import unittest

import campaign
import rule_compose as mix
import rule_compose_report as report
import rule_compose_trial as trial


class Compose(unittest.TestCase):
    def test_tensor_union_is_exact(self):
        first = dict.fromkeys(mix.GATE, 1)
        second = dict.fromkeys(mix.SEARCH, 2)
        self.assertEqual(len(mix.regions(first, second)), 11)
        self.assertRaises(ValueError, mix.regions, {}, second)
        self.assertRaises(ValueError, mix.regions, first, {**second, mix.GATE[0]: 3})

    def test_each_endpoint_has_a_valid_worker(self):
        jobs = list(campaign.plan())
        for job in (mix.job(), trial.mute.job()):
            self.assertEqual(jobs.count(job), 1)
        for k, task in (
            *trial.TRIALS,
            *[(name, "tools") for name in trial.mute.FIELDS],
        ):
            job = trial.job(k, task)
            self.assertEqual(jobs.count(job), 1)
            self.assertIn(mix.DONE, job.requires)
            if k in trial.mute.FIELDS:
                self.assertIn(trial.mute.DONE, job.requires)
                self.assertIn(trial.marker("combined", "tools"), job.requires)
            if task == "tools":
                self.assertEqual(
                    job.command[2], trial.general.job("matched", "direct").command[2]
                )
        self.assertRaises(ValueError, trial.job, "removed", "logic")
        self.assertRaises(ValueError, trial.mute.path, "combined")

    def test_joint_and_distinct_losses(self):
        sets = {
            "raw": {0},
            "matched": {0, 1, 2},
            "search": {1, 2, 3},
            "combined": {0, 2, 4},
        }
        self.assertEqual(
            report.union_scores(sets, {0, 1, 2, 5}),
            [1, 3, 3, 4, 3, 1, 2, 2, 1, 4, 2, 2, 1],
        )
        self.assertEqual(report.union_scores(sets, None)[-4:], ["–"] * 4)

    def test_factored_edits_reject_metadata_change(self):
        from types import SimpleNamespace

        import numpy as np

        def reader(text):
            data = np.frombuffer(text, dtype=np.uint8)
            tensors = [
                SimpleNamespace(
                    data_offset=2, name="gate", tensor_type=12, data=data[2:5]
                )
            ]
            return SimpleNamespace(data=data, tensors=tensors)

        self.assertEqual(
            mix.changes(reader(b"ab001z"), reader(b"ab123z")), {"gate": (2, 5)}
        )
        self.assertRaises(ValueError, mix.changes, reader(b"ab001z"), reader(b"ac001z"))
        self.assertRaises(ValueError, mix.changes, reader(b"ab001z"), reader(b"ab001y"))

    def test_recoveries_must_be_the_lost_questions(self):
        observed = report.decomposition(
            {0, 2, 4}, [{0, 1, 2}, {1, 2, 3}, {0, 3, 4}, {1, 4}]
        )
        self.assertEqual(
            observed,
            [
                [3, 1, 1, 1, 2, 2, 1, 1],
                [3, 2, 2, 2, 1, 2, 1, 1],
                [2, 1, 2, 1, 2, 2, 0, 0],
            ],
        )
