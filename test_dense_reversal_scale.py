from unittest import TestCase

import dense_reversal_scale as d
import dense_scale_pairs as pairs


class Opposites(TestCase):
    def test_evidence_and_verdict_are_separate(self):
        yes, no = ("YES", "YES"), ("NO", "NO")
        self.assertEqual(pairs.outcome(yes, no), "both")
        self.assertEqual(pairs.outcome(yes, ("YES", "NO")), "yes")
        self.assertEqual(pairs.outcome(no, ("NO", "YES")), "no")
        self.assertEqual(pairs.outcome(("YES", "NO"), ("NO", "YES")), "reversed")
        self.assertEqual(pairs.outcome(no, None), "one")
        self.assertEqual(pairs.outcome(None, None), "neither")
        with self.assertRaises(ValueError):
            pairs.outcome(yes, yes)

    def test_cannot_join_across_sources_or_records(self):
        a = ("A", ("x", "y"))
        b = ("B", ("x", "y"))
        ids = {pairs.item(a, True), pairs.item(b, False)}
        self.assertEqual(pairs.paired({a, b}, ids), set())
        ids.add(pairs.item(a, False))
        self.assertEqual(pairs.paired({a, b}, ids), {a})
        with self.assertRaises(ValueError):
            pairs.paired({a}, ids)

    def test_first_token_intervention(self):
        group = [([j], [9, 3, 2]) for j in range(12)]
        for i in d.CHOICES:
            group[i][1][0] = 6
            group[i + 6][1][0] = 4
        ordered = d.ordered(group, (4, 6))
        self.assertEqual([y for x, y in ordered], [[4], [6]] * 3 + [[9]] * 6)
        self.assertEqual([x[0] for x, _ in ordered[:2]], [8, 2])
        group[2][1][1] = 1
        with self.assertRaises(ValueError):
            d.ordered(group, (4, 6))

    def test_scale_effect_is_the_direct_forward_difference(self):
        import torch

        rng = torch.Generator().manual_seed(92)

        def normal(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.float64)

        z, w, u = normal(6, 4, 8), normal(5, 32), normal(5)
        step = normal(5, 4) * 0.05
        scale = normal(6).abs() + 1
        feats, error = d.project(z, w, u, scale)
        self.assertLess(error, 1e-12)
        adjusted = w * (1 + step.repeat_interleave(8, 1))
        shift = (z.flatten(1) @ (adjusted - w).T @ u) / scale
        torch.testing.assert_close((feats * step).sum((1, 2)), shift)

    def test_equal_center_and_mask(self):
        import torch

        rng = torch.Generator().manual_seed(53)
        a = torch.randn(4, 12, 7, 5, generator=rng)
        margins = torch.randn(4, 12, generator=rng)
        mask = torch.ones((7, 5), dtype=torch.bool)
        mask[:, 3] = False
        plan = d.solve(a, margins, mask)
        for delta in plan.values():
            self.assertTrue((delta[~mask] == 0).all())
            self.assertLessEqual(float(delta.abs().max()), d.LIMIT + 1e-6)
        torch.testing.assert_close(
            plan[d.DIRECT].sort().values, plan[d.ROTATE].sort().values
        )
        self.assertFalse(torch.equal(plan[d.DIRECT], plan[d.CENTER]))
        _, goal = d.design(a.flatten(2), margins)
        g = goal.reshape(4, 12, 2)
        torch.testing.assert_close(g[:, :3, 0], g[:, :3, 1])
        self.assertTrue((g[:, 3:, 1] == 0).all())
        self.assertTrue((g[:, 6:] == 0).all())
        torch.testing.assert_close(
            g[:, 3:6, 0] + (margins[:, :6:2] - margins[:, 1:6:2]) / 2,
            torch.full((4, 3), 2.0),
        )

    def test_full_vocab_and_order(self):
        self.assertEqual(
            d.stats(
                [
                    [
                        [2, 1, 2, -2, -2, -1] + [0] * 6,
                        [True, False, True, True, False, False] + [True] * 6,
                        [],
                    ]
                ]
            )[:4],
            [3, 2, 1, 3],
        )

    def test_trial_dependencies(self):
        import dense_reversal_trial as t

        for mode in (t.v.TOOLS, t.v.THINK):
            jobs = list(t.study.jobs(mode))
            self.assertEqual(len({j.marker for j in jobs}), 8)
            for i, k in enumerate(d.f.CUTS):
                j = d.job(k)
                self.assertEqual(j.command[1], "dense_reversal_scale.py")
                for idx, job in enumerate(jobs[i::2]):
                    self.assertIn(j.marker, job.requires)
                    self.assertIn(t.prior.marker(k, d.e.OWN, mode), job.requires)
                    self.assertEqual(job.command[-4], "dense_reversal_trial.py")
                    if idx:
                        self.assertIn(jobs[i + 2 * idx - 2].marker, job.requires)
                    if mode == t.v.THINK:
                        self.assertIn(
                            t.study.marker(k, t.RESTORE, t.v.TOOLS), job.requires
                        )
