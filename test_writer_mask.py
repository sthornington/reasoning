"""Check masked activations, minimum-overlap matching and exact trajectory counts."""

import itertools
import math
import random
import unittest

import torch

import writer_mask as m


class Mask(unittest.TestCase):
    def test_norm_and_minimum_overlap(self):
        rng = random.Random(841)
        for size in range(2, 9):
            values = [rng.random() for _ in range(size)]
            for count in range(1, size):
                missing = sorted(rng.sample(range(size), count))

                def objective(group, missing=missing, values=values):
                    x, y = (
                        sorted(math.log(values[i]) for i in a) for a in (group, missing)
                    )
                    return len(set(group) & set(missing)), sum(
                        abs(i - j) for i, j in zip(x, y, strict=True)
                    )

                best = min(
                    objective(g) for g in itertools.combinations(range(size), count)
                )
                controls = m.masks(values, missing, rng)
                self.assertEqual(objective(controls["matched"]), best)
                self.assertEqual(objective(controls["random"])[0], best[0])
        self.assertRaises(ValueError, m.masks, [1, 2], [1, 1], rng)

    def test_adapter_response(self):
        gen = torch.Generator().manual_seed(46)
        a = torch.randn(4, 36, generator=gen).half()
        b = torch.randn(11, 4, generator=gen).half()
        old = a.clone()
        expected = (b.double() @ a.double()).view(11, 6, 6).square().sum((0, 2))
        torch.testing.assert_close(m.energy(a, b, 6), expected)
        masked = m.mask(a, [0, 2], 6)
        self.assertTrue(torch.equal(a, old))
        self.assertEqual(masked[:, :6].count_nonzero(), 0)
        m.check_branch(a, b, (masked, b), [0, 2], 6, gen)
        self.assertRaises(ValueError, m.check_branch, a, b, (masked, b), [0, 1], 6, gen)
        self.assertRaises(
            ValueError, m.check_branch, a, b, (masked, -b), [0, 2], 6, gen
        )

    def test_switches(self):
        self.assertEqual(
            m.decompose({1, 2, 3, 4, 5}, {2, 3, 4, 6, 7}, {3, 4, 5, 6, 8, 9}),
            [2, 1, 1, 1, 1, 2],
        )

    def test_campaign(self):
        import campaign

        plan = list(campaign.plan())
        pos = {job.marker: i for i, job in enumerate(plan)}
        self.assertEqual(len(pos), len(plan))
        for n in m.q.t.WIDTHS:
            self.assertIn(m.mapping(n), plan)
            for catalog, mode in (
                ("first", "direct"),
                ("independent", "direct"),
                ("independent", "deliberating"),
            ):
                jobs = list(m.jobs(n, mode, catalog))
                self.assertEqual(len(jobs), 3)
                for job in jobs:
                    self.assertIn(job, plan)
                    for dependency in job.requires:
                        self.assertLess(pos[dependency], pos[job.marker])
