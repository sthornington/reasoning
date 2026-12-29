"""Check the additive error identity and each paired teacher outcome."""

import unittest

import torch

import campaign
import channel_geometry as g


class Response(unittest.TestCase):
    def test_paired_bootstrap_uses_same_weights_and_task_strata(self):
        a = [[1.0, 4.0, 0.0, 5.0]] * 32
        b = [[1.0, 1.0, 0.0, 2.0]] * 16 + [[1.0, 4.0, 0.0, 5.0]] * 16
        self.assertEqual(
            g.intervals("premise", a, b, 80),
            [
                "+30.00 to +30.00",
                "+0.00 to +0.00",
                "+30.00 to +30.00",
                "+30.00 to +30.00",
            ],
        )
        self.assertRaises(ValueError, g.intervals, "fresh", a, b)

    def test_shrinking_is_distinct_from_turning(self):
        t = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
        a = torch.tensor([[0.0, 2.0], [0.0, 1.0], [0.0, 3.0]])
        b = torch.tensor([[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]])
        old = g.geometry(t, a)
        now = g.geometry(t, b)
        self.assertEqual(g.effect(old[0], now[0]), (3.0, 0.0, 3.0, -1.0, 0.0))
        self.assertEqual(g.effect(old[1], now[1]), (0.0, 2.0, 2.0, 0.0, 1.0))
        self.assertEqual(g.effect(old[2], now[2]), (10.0, -4.0, 6.0, -2.0, -1.0))
        self.assertEqual(g.summarize(old, now)[-3:], [3, 2, 1])

    def test_weighted_sum_matches_direct_distance(self):
        generator = torch.Generator().manual_seed(439)

        def records():
            return torch.randn((32, 24), generator=generator)

        target, a, b = records(), records(), records()
        before, after = g.geometry(target, a), g.geometry(target, b)
        s = g.summarize(before, after)
        expected = (
            100
            * (
                1
                - (b.double() - target).square().sum()
                / (a.double() - target).square().sum()
            ).item()
        )
        self.assertAlmostEqual(float(s[4]), expected, delta=0.0051)
        self.assertAlmostEqual(float(s[2]) + float(s[3]), expected, delta=0.011)
        self.assertRaises(ValueError, g.geometry, target, a[:3])
        self.assertRaises(ValueError, g.decompose, [1.0, 1.0, 2.0, 0.0])
        self.assertRaises(ValueError, g.decompose, [1.0, 1.0, 0.0, 1.0])
        self.assertRaises(ValueError, g.decompose, [1.0, 0.0, 0.0, 1.0])

    def test_condition_on_solved_teacher_pairs(self):
        old = [[1.0, 4.0, 0.0, 5.0]] * 3
        now = [[1.0, 1.0, 0.0, 2.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 0.0]]
        args = (old, now, ["a", "b", "c"], {"a", "b"}, {"b"}, {"a", "c"})
        self.assertEqual(g.decisions(*args), [2, 1, 1, 1, 1, 0, 1, 1, 1])
        self.assertRaises(ValueError, g.decisions, *args[:-1], {"bad"})

    def test_panels_and_widths_have_independent_sources(self):
        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(g.job()), 1)
        for dep in g.job().requires:
            self.assertIn(dep, [j.marker for j in jobs[: jobs.index(g.job())]])
        keys = {k for n in g.s.SIZES for k in g.keys(n)}
        self.assertEqual(len(keys), 8)
        self.assertFalse(any("teacher" in k for k in keys))
        self.assertEqual(set(g.SIZES), {"fresh", "repeat", "premise"})
