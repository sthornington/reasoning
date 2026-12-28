"""Exercise greedy divergence, fixed code counts, setup and paired follow-through."""

import unittest
from unittest.mock import Mock, patch

import torch

import campaign
import capacity_prefix as p
import capacity_space as space
import capacity_starts as s


class Prefix(unittest.TestCase):
    def test_first_wrong_included_and_later_tokens_have_zero_gradient(self):
        ok = torch.tensor([False, True, True, True, False, False, True, True])
        for use_prefix in (True, False):
            losses = torch.tensor(
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], requires_grad=True
            )
            history = []
            score = p.objective(use_prefix, history)(losses, ok, [3, 3, 2])
            self.assertEqual(history, [0, 1, 2])
            score.backward()
            expected = (
                [1, 0, 0, 0.5, 0.5, 0, 0.5, 0.5]
                if use_prefix
                else [1 / 3] * 6 + [0.5, 0.5]
            )
            torch.testing.assert_close(losses.grad, torch.tensor(expected))
            self.assertAlmostEqual(float(score.detach()), 13 if use_prefix else 14.5)

    def test_each_output_row_receives_exactly_one_current_gradient_update(self):
        n = p.STEPS * 3
        levels = torch.zeros(n, 6, dtype=torch.int8)
        weights = torch.full_like(levels, 0.25, dtype=torch.float)
        prev = None
        for step in range(p.STEPS):
            grad = torch.ones_like(weights)
            grad[:, step] = -10
            item = (None, levels, weights, *p.base.directions(levels, weights, grad, 1))
            prev = p.update(item, prev, step)
            self.assertEqual(int(p.intermediate(prev).count_nonzero()), (step + 1) * 3)
            with self.assertRaises(ValueError):
                p.update(item, prev, step)
        codes, final = p.base.proposed(prev, 1)
        self.assertTrue(torch.equal(final, p.intermediate(prev)))
        self.assertTrue(torch.equal(codes.argmax(1), torch.arange(n) % p.STEPS))
        self.assertTrue((codes.sum(1) == 1).all())
        self.assertEqual(int(levels.count_nonzero()), 0)

    def test_registered_files_and_coverage(self):
        plan = list(campaign.plan())
        job = p.job()
        self.assertEqual(plan.count(job), 1)
        self.assertLess(plan.index(p.base.job()), plan.index(job))
        for mode in s.c.PANELS:
            for trial in s.c.jobs(mode, p.m.PREFIX):
                self.assertEqual(plan.count(trial), 1)
                self.assertIn(p.DONE, trial.requires)
                self.assertLess(plan.index(job), plan.index(trial))
        for j in s.jobs(p.m.PREFIX):
            self.assertEqual(plan.count(j), 1)
            for dep in j.requires:
                self.assertTrue(any(m.marker == dep for m in plan[: plan.index(j)]))
        for k, j in zip(space.FILES, space.jobs(), strict=True):
            self.assertEqual(plan.count(j), 1)
            self.assertEqual(j.requires, (s.marker(k), s.g.marker("teacher", "direct")))
            self.assertTrue(any(m.marker == s.marker(k) for m in plan[: plan.index(j)]))


class Separator(unittest.TestCase):
    def test_only_single_space_without_access_to_target(self):
        month, other = list(s.g.book.MONTHS.values())[:2]
        one, two = "WEB" + month, "WEB" + other
        data = [
            (one, 8, True),
            (two, 8, True),
            ("WEB " + month, 9, True),
            ("WEB", 2, True),
            ("WEB0000-00", 8, True),
            (one, 24, False),
            (one + ".", 9, True),
            ("web" + month, 8, True),
            ("WEB " + one, 10, True),
        ]
        cases, responses = space.repairs(list(range(len(data))), data)
        self.assertEqual(cases, [0, 1])
        self.assertEqual(
            responses, [("WEB " + month, 8, True), ("WEB " + other, 8, True)]
        )
        self.assertEqual(s.classify({"month": month}, one, True), "joined right")
        self.assertEqual(s.classify({"month": month}, two, True), "joined other")

    def test_real_student_owns_all_later_turns(self):
        student = Mock()
        cases = [{"name": "example"}]
        with (
            patch.object(space, "read", return_value={}),
            patch.object(space.g, "render", return_value=("a", "b")),
        ):
            engine = space.Resume(student, cases, [("WEB trial", 2, True)])
        with self.assertRaises(ValueError):
            engine.generate([("x", "b")], 24)
        self.assertEqual(engine.generate([("a", "b")], 24), [("WEB trial", 2, True)])
        student.generate.assert_not_called()
        engine.generate([("c", "d")], 24)
        student.generate.assert_called_once_with([("c", "d")], 24)
        with self.assertRaises(ValueError):
            engine.generate([], 768)
        with self.assertRaises(ValueError):
            space.evaluate(
                cases, [("WEB trial", 2, True)], [{"actions": [["web", "changed", 2]]}]
            )
