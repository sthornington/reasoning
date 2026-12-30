from unittest import TestCase

import dense_decision_fit as d
import dense_scale_trial as trial

p = d.pos


class DecisionTests(TestCase):
    def test_keep_size_endpoints_and_removed_indices(self):
        base = p.f.sample_positions(100)
        targets = {3, base[5], 97}
        plans = p.choices(100, targets)
        for result in plans.values():
            self.assertEqual(len(result), 16)
            self.assertEqual(sorted(set(result)), result)
            self.assertEqual((result[0], result[-1]), (0, 99))
        a, b = map(set, (plans[p.DECISION], plans[p.NEAR]))
        self.assertEqual(targets & a, targets)
        self.assertEqual(targets & b, {base[5]})
        self.assertEqual(set(base) - a, set(base) - b)
        self.assertEqual(len(a - b), 2)
        self.assertEqual(p.choices(5, (1, 4))[p.NEAR], list(range(5)))
        for bad in [[], [100], [-1]]:
            with self.assertRaises(ValueError):
                p.choices(100, bad)

    def test_distinguishes_work_and_decision(self):
        group = [([50], [3, 4, 35, 7, 8, 2]), ([51], [3, 5, 6, 35, 7, 9, 2])]
        (event,) = p.events("arithmetic", group)
        self.assertEqual(event, ("arithmetic", 0, 1, 1, 4, 5))
        self.assertEqual(
            d.task(group, event, "first"), [([50, 3], [4]), ([51, 3], [5])]
        )
        self.assertEqual(
            d.task(group, event, "crossed"),
            [([50, 3, 5, 6, 35, 7], [8]), ([51, 3, 4, 35, 7], [9])],
        )
        self.assertEqual(
            d.task(group, event, "empty"), [([50, 35, 7], [8]), ([51, 35, 7], [9])]
        )
        with self.assertRaises(ValueError):
            p.events("arithmetic", [group[0], ([51], [8, 9, 35, 7, 8, 2])])

    def test_finite_paired_logit_advantage(self):
        import torch

        z = torch.tensor(
            [[4, 2, 0], [2, 7, 1], [0, 0, 3], [0, 1, 0]], dtype=torch.float32
        )
        result = d.compare(z, torch.tensor([0, 1, 2, 2]))
        self.assertEqual(result, [(2, 7.0), (1, 0.0)])
        with self.assertRaises(ValueError):
            d.compare(z[:3], torch.tensor([0, 1, 1]))

    def test_tool_comparisons_have_no_later_work(self):
        group = [([1], [6, 2]), ([2], [6, 2])]
        event = ("command", 0, 1, 0, 0, 0)
        self.assertEqual(d.task(group, event, "first"), [([1], [6]), ([2], [6])])
        with self.assertRaises(ValueError):
            d.task(group, event, "crossed")

    def test_locked_budget_and_control(self):
        from route_revision import report_identifiers

        if not p.f.native.DONE.exists():
            self.skipTest("No local calibration records")
        with report_identifiers():
            sets = p.f.lessons()
            for sample, n, replaced in zip(sets, (6228, 1201), (210, 44), strict=True):
                stats = p.coverage(sample)
                self.assertEqual(sum(x["positions"] for x in stats.values()), n)
                self.assertEqual(sum(x["moved"] for x in stats.values()), replaced)
                for skill in ("arithmetic", "ordering", "logic"):
                    self.assertEqual(stats[skill]["answer even"], 0)
                for step in sample:
                    for kind, group in step.items():
                        selections = d.slots(kind, group)
                        self.assertEqual(
                            len(selections[p.NEAR]), len(selections[p.DECISION])
                        )
                        for ids in selections.values():
                            self.assertEqual(ids, sorted(set(ids)))
                            self.assertLess(max(ids), sum(len(x[1]) for x in group))

    def test_dependencies(self):
        for k in p.f.CUTS:
            for mode in (trial.v.TOOLS, trial.v.THINK):
                jobs = list(trial.followup(k, mode))
                self.assertEqual([j.command[-2] for j in jobs], list(trial.FOLLOWUP))
                prev = d.marker(k)
                for job in jobs:
                    self.assertIn(prev, job.requires)
                    self.assertIn(trial.marker(k, trial.e.OWN, mode), job.requires)
                    prev = job.marker
                    if mode == trial.v.THINK:
                        self.assertIn(
                            trial.marker(k, trial.REPEAT, trial.v.TOOLS), job.requires
                        )
