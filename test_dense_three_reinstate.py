import unittest
from types import SimpleNamespace

import dense_three_reinstate_report as r

s = r.study


class BlockInterventions(unittest.TestCase):
    def test_complementary_assignments_and_matched_costs(self):
        before = [[i, k] for i in range(1, 12) for k in range(5)][:53]
        extra = [
            [i, k + 5]
            for i, n in zip(s.BLOCKS, (3, 2, 3, 4, 3, 3, 3, 6), strict=True)
            for k in range(n)
        ]
        after = before + extra
        plans = s.masks(before, after)
        full = set(map(tuple, extra))
        for i in s.BLOCKS:
            drop, add, other, other_add = [
                set(map(tuple, plans[k + str(i)][53:])) for k in s.METHODS
            ]
            self.assertEqual(drop, {x for x in full if x[0] == i})
            self.assertEqual(add, full - drop)
            self.assertEqual(other_add, full - other)
            self.assertFalse(drop & other)
            self.assertEqual(len(drop), len(other))
            self.assertTrue(all((j in s.ADAPTED) == (i in s.ADAPTED) for j, k in other))
        with self.assertRaises(ValueError):
            s.masks(before, list(reversed(after)))

    def test_no_alternative(self):
        with self.assertRaises(ValueError):
            s.groups([[2, 0], [1, 0]], 1)

    def test_sign_and_pair_distinction(self):
        qs = [
            SimpleNamespace(
                uid=str(i),
                group="group",
                kind="parcel",
                direction=0,
                code="ba",
                side=i,
                answer=a,
            )
            for i, a in enumerate(("A", "B"))
        ]
        raw = [([2], "A"), ([2], "B")]
        self.assertEqual(r.score(qs, raw, [1.0, -2.0])[:3], (2, 2, 2))
        v, h, k, p, d = r.score(qs, [raw[0], ([2], "NO")], [1.0, -2.0])
        self.assertEqual((v, h, k, p), (1, 2, 1, set()))
        self.assertEqual(list(d.values()), [3.0])
        with self.assertRaises(ValueError):
            r.score(qs[:1], raw[:1], [0.0])

    def test_count_only_prior_successes(self):
        self.assertEqual(
            r.recovery({1, 2, 3, 4}, {2, 3, 9}, {1, 3, 5}, {1, 2, 5, 9}), (2, 1, 1)
        )

    def test_ordering(self):
        first, run = s.jobs()
        self.assertIn(first.marker, run.requires)
        self.assertIn(s.trial.marker(s.trial.PANELS[0], s.trial.RESET), run.requires)
        self.assertEqual(s.ORDER[0], s.BASE)
        self.assertEqual(s.ORDER[-1], s.RESET)
        self.assertEqual(len(set(s.ORDER)), 35)
