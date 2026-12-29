"""Independent transfer panel and matched teacher accounting."""

import unittest

import campaign
import rule_fifth as f
import rule_fifth_report as r


class Fifth(unittest.TestCase):
    def test_new_groups_and_independent_labels(self):
        names = f.s.f.names.roles
        earlier = {
            frozenset(names(q.prompt))
            for b in f.t.PANELS.values()
            for q in b.questions()
        }
        now = {frozenset(names(q.prompt)) for q in f.questions()}
        self.assertEqual(len(now), 12)
        self.assertFalse(earlier & now)
        for q in f.questions():
            self.assertEqual(f.s.solve(q.prompt)[1], q.answer)
        self.assertRaises(ValueError, f.verified, {"direct": []})

    def test_sorted_cache_keeps_questions_attached_to_answers(self):
        qs = f.questions()
        keys = f.requests()
        self.assertNotEqual([q.prompt for q in qs], [p for _, p in keys])
        lookup = {k: i for i, k in enumerate(keys)}
        brief = {
            k: [i] * 15 + [1046, 3, 34, *f.d.reserve.END] for k, i in lookup.items()
        }
        long = {k: [i] * 15 + [18] * 122 + [3, 34] for k, i in lookup.items()}
        book = {24: brief, 768: long}
        runs = f.ordered_examples(book, qs, 24)
        calc = f.ordered_examples(book, qs, 768)
        for i, q in enumerate(qs):
            key = (f.w.r.live.DIRECT, q.prompt)
            self.assertEqual(runs["brief"][i], (brief[key], q.answer))
            self.assertEqual(
                runs["extended"][i], (long[key] + f.d.reserve.END, q.answer)
            )
            self.assertEqual(calc[i], (long[key], q.answer))
        del long[keys[7]]
        self.assertRaises(ValueError, f.ordered_examples, book, qs, 768)

    def test_plan_has_no_teacher_dependency_for_student(self):
        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(f.prepare()), 1)
        self.assertEqual(jobs.count(f.job("teacher", 768)), 1)
        for budget, models in ((24, f.SHORT), (768, f.LONG)):
            for k in models:
                task = f.job(k, budget)
                self.assertEqual(jobs.count(task), 1)
                self.assertIn(f.INPUTS, task.requires)
                self.assertNotIn(f.marker("teacher", budget), task.requires)
        self.assertRaises(ValueError, f.job, "teacher", 24)
        self.assertRaises(ValueError, f.job, "pooled", 768)

    def test_primary_endpoint_includes_teacher_losses(self):
        row = r.result("Calculation", 768, "same", {2, 3, 4}, {1, 2}, {0, 1, 2})
        cells = [item.strip() for item in row.split("|")[1:-1]]
        self.assertEqual(cells[3:6], ["3", "2", "1"])
        self.assertEqual(cells[7:12], ["3", "1", "2", "0", "1"])
        self.assertEqual(
            r.result("brief", 24, "same", set(), set(), None).count("–"), 6
        )

    def test_forecast_must_precede_all_model_answers(self):
        from pathlib import Path
        from unittest.mock import patch

        import rule_forecast as fo

        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(fo.job()), 1)
        for budget, models in ((24, f.SHORT), (768, f.LONG)):
            for k in models:
                self.assertIn(fo.DONE, f.job(k, budget).requires)
        self.assertIn(fo.DONE, f.job("teacher", 768).requires)
        with patch.object(Path, "exists", return_value=True):
            self.assertRaises(ValueError, fo.ensure_blind)

    def test_gains_and_losses_must_share_case_and_direction(self):
        import rule_forecast_report as report

        self.assertEqual(
            report.overlaps({0, 1}, {1, 2, 3}, {0, 3}, {2, 4}), [2, 2, 1, 1, 2, 1]
        )
        self.assertEqual(
            report.overlaps({0, 1}, {1, 2, 3}, None, None), [2, "–", "–", 1, "–", "–"]
        )
