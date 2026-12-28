import unittest

import torch

import campaign
import rule_fresh
import rule_subset as s
import rule_subset_report as report


class Subsets(unittest.TestCase):
    def test_pairwise_sensitivity_and_scale(self):
        base = torch.tensor([[0.0], [2.0], [4.0], [7.0]])
        full = base.flip(0)
        mixed = torch.cat((base[:2] + 100, full[2:] - 10))
        self.assertEqual(s.errors(base, full, mixed, 1), [0, 0])
        self.assertEqual(s.errors(base, full, base, 1), [0, 1])
        self.assertEqual(s.errors(base, full, full, 1), [1, 0])
        self.assertEqual(s.errors(base, full, (base + full) / 2, 1), [0.25, 0.25])
        self.assertRaises(ValueError, s.errors, base, base, full, 1)
        self.assertRaises(ValueError, s.errors, base, full, full[:-1], 1)

    def test_calibration_uses_no_answers(self):
        cases = {
            s.tag(g): {"errors": [sum(g), 0], "margin": [sum(g)]} for g in s.SUBSETS
        }
        self.assertEqual(len(cases), 16)
        self.assertEqual(s.select(cases), {s.KEEP: [4, 7], s.CONTROL: [17, 25]})
        for v in cases.values():
            v["margin"] = [-x for x in v["margin"]]
        self.assertEqual(s.select(cases)[s.KEEP], [4, 7])
        for v in cases.values():
            v["errors"] = [1, 1]
        self.assertRaises(ValueError, s.select, cases)

    def test_no_overlap_with_transfer_questions(self):
        used = {q.prompt for q in rule_fresh.fresh.panel()[0]}
        for split, (_, count) in s.SPLITS.items():
            qs = s.examples(split)
            self.assertEqual(len(qs), 2 * count + 96)
            self.assertEqual(len({q.prompt for q in qs} - used), len(qs))
            used.update(q.prompt for q in qs)

    def test_plan_checks_frozen_export_before_trials(self):
        jobs = list(campaign.plan())
        fit = s.job()
        self.assertEqual(jobs.count(fit), 1)
        self.assertIn(s.n.DONE, fit.requires)
        self.assertNotIn(rule_fresh.fresh.INPUTS, fit.requires)
        for k in s.r.rm.SUBSET:
            consumers = [j for j in jobs if j.key.endswith("-" + k)]
            self.assertEqual(len(consumers), 9)
            self.assertEqual(s.f.marker(k), fit.marker)
            self.assertTrue(all(jobs.index(j) > jobs.index(fit) for j in consumers))
            self.assertEqual(sum(rule_fresh.marker(k) == j.marker for j in jobs), 1)

    def test_constant_answers_count_only_valid_choices(self):
        qs = s.evidence("discovery")[:2]
        key = qs[0].uid.rsplit("-", 1)[0]

        def check(pred, done=True):
            rows = [
                {"uid": q.uid, "pred": answer, "done": done}
                for q, answer in zip(qs, pred, strict=True)
            ]
            data = {"rows": rows, "calls": [[1, [[746, "limit"]] * 2]]}
            return report.decisions(qs, data)[key]

        right = [q.answer for q in qs]
        self.assertEqual(check(right), ("right", True))
        self.assertEqual(check(right[::-1]), ("reversed", True))
        self.assertEqual(check(["A", "a"]), ("constant", True))
        self.assertEqual(check(["A", "a"], False), ("invalid", True))
        self.assertEqual(check(["", ""]), ("invalid", True))
        self.assertEqual(check(["AB", "AB"]), ("invalid", True))
