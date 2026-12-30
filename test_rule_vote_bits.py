import itertools
import unittest
from collections import Counter

import numpy as np

import rule_vote_bits as v
import rule_vote_bits_trial as t


class PrecisionTest(unittest.TestCase):
    def test_exact_budget_interaction(self):
        widths = [768, 1536, 1536, 2304]
        scores = [[1, 2, 0.2], [4, 0.5, 4.5], [2, 1, 2.2], [3, 5, 6]]
        for target in range(17):
            _score, pick = min(
                (sum(([0] + r)[m] for m, r in zip(z, scores, strict=True)), z)
                for z in itertools.product(range(4), repeat=4)
                if sum(m.bit_count() * w // 768 for m, w in zip(z, widths, strict=True))
                == target
            )
            self.assertEqual(v.choose(widths, scores, target), list(pick))
        self.assertEqual(v.choose(widths, scores, 2), [3, 0, 0, 0])
        self.assertRaises(ValueError, v.choose, widths, scores, 17)
        self.assertRaises(ValueError, v.choose, [768], [[1, 2, float("inf")]], 1)
        self.assertRaises(ValueError, v.choose, [600], [[1, 2, 3]], 1)

    def test_matched_control(self):
        w = [3072, 5376, 7680] * 8
        plan = [0, 1, 2, 3] * 6
        other = v.shuffle(w, plan)
        self.assertNotEqual(other, plan)
        self.assertEqual(v.shuffle(w, plan), other)
        self.assertEqual(
            Counter(zip(w, plan, strict=True)), Counter(zip(w, other, strict=True))
        )
        base = {"bytes": 1621321088}
        self.assertEqual(v.expected(base, v.GUIDED), 1382565248)
        self.assertEqual(v.expected(base, v.SHUFFLE), 1382565248)
        self.assertEqual(
            v.expected(base, v.FFN) + v.expected(base, v.TABLE),
            base["bytes"] + v.expected(base, v.GUIDED),
        )

    def test_cost_separates_group_offsets(self):
        y = np.random.default_rng(14).normal(size=(324, 12))
        np.testing.assert_allclose(v.costs(2 * y, y), [4] * 4)
        common = np.zeros_like(y)
        common[:216] = np.arange(24).repeat(9)[:, None]
        a, b, c, d = v.costs(common, y)
        self.assertGreater(a, 0)
        self.assertEqual((b, c, d), (0, 0, 0))
        common[:216] = np.tile(np.arange(3), 72)[:, None]
        self.assertEqual(v.costs(common, y)[2], 0)
        self.assertGreater(v.costs(common, y)[3], 0)
        common[:216] = np.tile(np.arange(3).repeat(3), 24)[:, None]
        self.assertGreater(v.costs(common, y)[2], 0)
        self.assertEqual(v.costs(common, y)[3], 0)
        self.assertRaises(ValueError, v.costs, y[:216], y[:216])

    def test_arms_and_restoration(self):
        import campaign
        import rule_anchor_trial as a

        p = list(campaign.plan())
        jobs = {j.key: j for j in p}
        self.assertEqual(len(jobs), len(p))
        for j in (*t.early_jobs(), *t.extra_jobs()):
            self.assertEqual(jobs[j.key], j)
        for k in v.ARMS:
            self.assertEqual(a.family(k), (v, v.reset))
            self.assertIn(t.marker(k), t.job(v.reset).requires)
            self.assertIn(a.marker(k, "direct"), a.job(v.reset, "direct").requires)
            self.assertEqual(v.path(k), v.s.path(v.PARENT))
        self.assertIn(v.reset, a.PACKED_RESETS)
        self.assertIn(t.b.marker(v.PARENT), t.job(v.reset).requires)
        self.assertRaises(ValueError, v.model, v.reset)
