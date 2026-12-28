"""Crossover question alignment, reader control and paired attribution."""

import itertools
import unittest

import writer_cross as c


class Cross(unittest.TestCase):
    def test_work(self):
        self.assertEqual(c.prefix([90, 91, 35, 9, 2]), [90, 91])
        self.assertEqual(c.prefix([6, 2]), [6])
        self.assertRaises(ValueError, c.prefix, [19] * (c.live.reserve.CAP + 1))
        prompts = [[1, 34], [1, 7, 8, 34]]
        values = [[3, 4, 5], [6, 7, 8, 9]]
        counts = c.counts([[3, 4], [6, 2]])
        self.assertEqual(counts, [2])
        end = c.live.reserve.END
        self.assertEqual(
            c.assemble(prompts, values, counts, "partner"),
            [prompts[0] + [6, 7] + end, prompts[1] + [3, 4] + end],
        )
        self.assertEqual(
            c.assemble(prompts, values, counts, "matched"),
            [prompts[0] + [3, 4] + end, prompts[1] + [6, 7] + end],
        )
        self.assertEqual(
            c.assemble(prompts, [], counts, "empty"), [p + end for p in prompts]
        )
        self.assertRaises(ValueError, c.assemble, prompts, values, [5], "matched")
        self.assertRaises(
            ValueError, c.assemble, prompts, [[4, 35], values[1]], counts, "matched"
        )
        self.assertRaises(ValueError, c.counts, [[5, 3], [4]])
        long = [[6] * 120] * 2
        self.assertEqual(
            c.assemble(prompts, long, [120], "short")[0], prompts[0] + [6] * 96 + end
        )

    def test_replay(self):
        class Reader:
            def __init__(self):
                self.calls = 0

            def complete(self, part, limit, *, cache_prompt):
                self.calls += 1
                return [{"tokens": [self.calls, 2]} for _ in part]

        self.assertRaises(ValueError, c.complete, Reader(), [[1]], True)

    def test_interaction(self):
        for a, b, v, d in itertools.product(range(2), repeat=4):
            x, y, rest = c.contributions(a, b, v, d)
            self.assertEqual(x + y, d - a)
            self.assertEqual(x, b - a + rest / 2)
            self.assertEqual(y, v - a + rest / 2)
        self.assertEqual(c.pair_scores(["right", "right", "other", "right"]), [1, 0])
        self.assertEqual(c.estimate([[0, 0], [1, 1], [0, 0], [1, 1]])[0], "+2.0")

    def test_order(self):
        import campaign

        all_jobs = list(campaign.plan())
        idx = {j.marker: i for i, j in enumerate(all_jobs)}
        self.assertEqual(len(idx), len(all_jobs))
        for n in c.t.WIDTHS:
            for teacher in c.e.TEACHERS:
                trial = c.job(n, teacher)
                self.assertIn(trial, all_jobs)
                for dep in trial.requires:
                    self.assertLess(idx[dep], idx[trial.marker])
