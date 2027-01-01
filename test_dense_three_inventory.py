"""Unit checks for leakage and containment in the inventory challenge."""

import re
from collections import Counter, defaultdict
from unittest import TestCase

import dense_three_inventory as x


class InventoryTests(TestCase):
    def test_matched_answer_and_irrelevant_counts(self):
        for seed in (2, 4, 13, 419):
            qs = x.generate(seed)[x.s.TEST]
            self.assertEqual(len(qs), 480)
            self.assertEqual(Counter(q.kind for q in qs), {k: 96 for k in x.KINDS})
            groups = defaultdict(dict)
            for q in qs:
                nums = list(map(int, re.findall(r"\b\d+\b", q.prompt)))
                self.assertEqual(len(nums), 4)
                _other, start, removed, limit = nums
                self.assertEqual((start - removed >= limit), bool(q.side))
                self.assertEqual(
                    q.answer, x.s.CODES[q.code][int(q.side != q.direction)]
                )
                key = q.group.rsplit("-", 1)[1], q.direction, q.code
                groups[key][q.kind, q.side] = nums
            self.assertEqual(len(groups), 48)
            for rows in groups.values():
                self.assertEqual(len(rows), 10)
                for side in (0, 1):
                    values = [rows[k, side] for k in x.KINDS]
                    self.assertEqual(len({(a - r, l) for _, a, r, l in values}), 1)
                    self.assertEqual(values[0][0], values[0][2] + values[0][3])
                    for base in ("start", "remove"):
                        lo, hi = [rows[base + "_" + d, side] for d in ("low", "high")]
                        self.assertEqual(lo[1:], hi[1:])
                        self.assertLess(lo[0], lo[1])
                        self.assertGreater(hi[0], hi[1])
                for kind in x.KINDS:
                    a, b = [rows[kind, s] for s in (0, 1)]
                    change = [
                        j for j, (u, v) in enumerate(zip(a, b, strict=True)) if u != v
                    ]
                    self.assertEqual(change, [2] if kind.startswith("remove") else [1])

    def test_seed_replay_and_limits(self):
        self.assertEqual(x.generate(7), x.generate(7))
        self.assertNotEqual(x.generate(7), x.generate(8))
        with self.assertRaises(ValueError):
            list(x.variants(50, 21, 5, 6, 4))

    def test_joint_requires_match_on_problem_and_code(self):
        from dense_three_inventory_report import joint

        data = {(f"shelf-{k}-0", "ab") for k in x.KINDS}
        self.assertEqual(joint(data)["all"], {("0", "ab")})
        data.remove(("shelf-remove_high-0", "ab"))
        data.update({("shelf-remove_high-1", "ab"), ("shelf-remove_high-0", "ba")})
        self.assertEqual(joint(data)["start"], {("0", "ab")})
        self.assertEqual(joint(data)["remove"], set())
        self.assertEqual(joint(data)["all"], set())
        self.assertRaises(ValueError, joint, {("shelf-remove_low-9", "ab")})
