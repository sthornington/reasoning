import re
from unittest import TestCase

import dense_three_policy_tile_report as r

t = r.t


class ArithmeticScreenTests(TestCase):
    def test_pair_construction(self):
        prompts = t.prompts()
        self.assertEqual(len(prompts), 864)
        self.assertEqual(len(set(prompts)), 864)
        for i, nums in enumerate(t.rows()):
            for j in (i, i + t.WIDTH):
                self.assertEqual(
                    tuple(map(int, re.findall(r"\d+", prompts[j][1]))), nums
                )
            a, b, used, threshold = nums
            self.assertEqual(t.target(nums) == "YES", a + b - used >= threshold)
            if i % 2 == 0:
                other = t.rows()[i + 1]
                self.assertEqual(
                    sum(x != y for x, y in zip(nums, other, strict=True)), 1
                )
                self.assertEqual(
                    t.target(nums) == t.target(other), t.index(i) in (3, 5)
                )
                self.assertEqual(used == other[2], t.index(i) < 3)
        self.assertEqual(len(list(r.milestones())), 12)
        self.assertEqual(len(list(t.jobs(t.n.MODELS[0]))), 5)

    def test_rule_and_arithmetic(self):
        self.assertEqual(t.fit_cut(), 9)
        rows = t.rows()
        x = [t.target(v) for v in rows]
        y = [t.rule(v[2], 9) for v in rows]
        self.assertEqual(r.summarize(rows, x, 9)[:4], (432, 432, 216, 168))
        self.assertEqual(r.summarize(rows, y, 9), (432, 240, 24, 72, 432))
        self.assertRaises(ValueError, r.summarize, rows, y[:-1], 9)
        self.assertRaises(ValueError, list, r.diagnostic("model", "arm", x))
        results = list(r.diagnostic("model", "arm", x * 2))
        self.assertEqual(len(results), 12)

    def test_reference(self):
        ref = t.reference()
        self.assertNotEqual(ref.ROOT, t.p.ref.ROOT)
        self.assertEqual(t.teacher_job().requires, (t.p.job().marker,))
        self.assertEqual(ref.panel.advance([], []), [])
        self.assertEqual(
            t.teacher_score([1, 2], [(" YES ", 1, True), ("NO", 2, False)], []),
            ["YES", ""],
        )
        self.assertRaises(ValueError, t.teacher_score, [1], [], [])
