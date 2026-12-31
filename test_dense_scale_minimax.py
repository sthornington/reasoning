"""Check exact allocation, nonlinear deletion scores, physical budgets and endpoints."""

from itertools import product
from random import Random
from unittest import TestCase

import dense_scale_minimax_report as r

d, s, t = r.d, r.s, r.trial


class MinimaxTest(TestCase):
    def test_global_optimum(self):
        rng = Random(824)
        for _ in range(24):
            data = [
                {n: [rng.randrange(12) for _ in range(4)] for n in range(1, 5)}
                for _ in range(4)
            ]
            for quota in (4, 7, 10, 14, 16):

                def objective(choice, data=data):
                    views = [layer[n] for n, layer in zip(choice, data, strict=True)]
                    return max(map(max, views)), sum(map(sum, views)), choice

                best = min(
                    objective(ids)
                    for ids in product(range(1, 5), repeat=4)
                    if sum(ids) == quota
                )
                self.assertEqual(s.optimize(data, quota), best[-1])
        self.assertRaises(ValueError, s.optimize, data, 17)
        self.assertRaises(ValueError, s.optimize, [{1: [1, 1, 1, float("nan")]}], 1)
        ties = [{1: [1] * 4, 2: [1] * 4}] * 3
        self.assertEqual(s.optimize(ties, 4), (1, 1, 2))

    def test_secondary_objective(self):
        # The last site forces 8. Spending less peak on the first two alone
        # would incorrectly discard the lower-total solution.
        data = [{1: [6] * 4, 2: [7, 0, 0, 0]}, {1: [0] * 4, 2: [1] * 4}, {1: [8] * 4}]
        self.assertEqual(s.optimize(data, 4), (2, 1, 1))

    def test_joint_intervention(self):
        import numpy as np

        rng = np.random.default_rng(504)
        x = rng.normal(size=(s.z.STEPS * s.z.N, 8)).astype("f")
        contributions = rng.normal(size=(6, len(x), 8)).astype("f") * 0.05
        contributions[0] = -contributions[4]
        order = [4, 0, 5, 1, 2, 3]
        gain = rng.normal(size=8).astype("f")
        actual, err = s.evaluate(x, contributions, gain, 1e-6, order, [1, 2, 4])
        self.assertLess(err, 2e-6)
        self.assertTrue(np.all(actual[0] > 0))
        self.assertEqual(actual[1].max(), 0)
        orig = x + contributions.sum(axis=0)
        norm = s.prior.normalize(orig, gain, 1e-6)
        masks = np.stack([contributions[order[:n]].sum(axis=0) for n in [1, 2, 4]])
        expected = s.prior.score(norm, s.prior.normalize(orig - masks, gain, 1e-6))
        np.testing.assert_allclose(actual.mean(axis=1), expected, rtol=1e-6)

    def test_budgets(self):
        rows = [
            {
                m: [[i * (k + 1)] * 4 for i in range(1, s.LIMIT + 1)]
                for m in ("joint", "sum")
            }
            for k in s.f.LAYERS
        ]
        plan = s.allocate(rows)
        for n in s.CUTS:
            actual, rotated = (plan[m + str(n)] for m in ("joint", "rotate"))
            self.assertNotEqual(actual, rotated)
            for g in s.CLASSES:
                self.assertEqual(
                    sorted(actual[k] for k in g), sorted(rotated[k] for k in g)
                )
            for v in (actual, rotated):
                widths = d.widths(v, n)
                self.assertEqual(widths[-3:], [8448] * 3)
                self.assertEqual(sum(8448 - k for k in widths), 23 * 256 * n)
                self.assertEqual(sum(8448 - widths[k] for k in s.ADAPTED), 14 * 256 * n)
            bad = [n] * 23
            bad[0] += 1
            bad[1] -= 1
            self.assertRaises(ValueError, d.widths, bad, n)

    def test_controls(self):
        tasks = list(d.prepare())
        for mode in t.MODES:
            items = list(t.jobs(mode))
            self.assertEqual(len(items), 7)
            self.assertTrue(all(p.marker in items[-1].requires for p in items[:-1]))
            for item in items:
                self.assertIn(d.READY, item.requires)
                self.assertIn(s.TEST, item.requires)
                self.assertEqual(item.command[-3:-1], (t.SCRIPT.name, mode))
            tasks.extend(items)
        self.assertEqual(len(tasks), len({v.key for v in tasks}))
        self.assertEqual(len(tasks), len({v.marker for v in tasks}))

    def test_strict_comparison(self):
        scores = {"new": (3, 3), "old": (2, 2)}
        draws = [scores, scores]
        self.assertTrue(r.passed(draws, {"new": (4, 3), "old": (2, 3)}, "old", "new"))
        for result in ((2, 4), (4, 2)):
            self.assertFalse(
                r.passed(draws, {"new": result, "old": (2, 3)}, "old", "new")
            )
            self.assertFalse(
                r.passed([scores, {**scores, "new": result}], scores, "old", "new")
            )
        self.assertRaises(ValueError, r.passed, [scores], scores, "old", "new")
