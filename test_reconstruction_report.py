"""The same teacher pair must be present in all four cells of the interaction."""

import unittest
from collections import Counter
from itertools import product

import reconstruction_report as r


class MatchedDesign(unittest.TestCase):
    def test_joint_resampling(self):
        groups = {"a": [0, 1], "b": [2, 3, 4]}
        values = {0: 2, 1: -2, 2: 0, 3: 1, 4: 0}
        exact = Counter(
            sum(values[k] for k in subset)
            for subset in product(*([groups["a"]] * 2 + [groups["b"]] * 3))
        )
        self.assertEqual(r.pairs.contrast_distribution(groups, values), exact)
        self.assertEqual(
            r.interaction(groups, {0, 3}, {1}, {1}, {0}),
            [-1, 0, -1, 0, 1, " to ".join(f"{n:+d}" for n in r.pairs.interval(exact))],
        )
        self.assertRaises(ValueError, r.pairs.contrast_distribution, groups, {5: 1})
        self.assertRaises(ValueError, r.pairs.contrast_distribution, groups, {0: 1.1})
        self.assertRaises(
            ValueError, r.pairs.contrast_distribution, {"a": [0, 0]}, values
        )

    def test_identity_and_teacher_misses(self):
        reference = {
            "pairs": {1, 2, 3},
            "groups": {"left": {1, 2}, "right": {3}, "none": set()},
        }
        data = {"Intact": {"pairs": {1, 2, 4}}, "Individual fit": {"pairs": {2, 3, 4}}}
        groups, scores = r.matched(reference, data)
        self.assertEqual(scores, {"Intact": {1, 2}, "Individual fit": {2, 3}})
        self.assertEqual(
            next(r.contrasts(groups, scores))[:-1],
            ("Intact", "Individual fit", 2, 2, 1, 1, 1, 0),
        )
        reference["groups"]["right"].add(2)
        self.assertRaises(ValueError, r.matched, reference, data)

    def test_control_identity(self):
        for n in (14, 24):
            names = r.names(n)
            self.assertEqual(names["Block repack"], r.d.r.keys(n)[0])
            self.assertEqual(names["Earlier block fit"], r.d.r.keys(n)[1])
            self.assertNotEqual(names["Earlier block fit"], names["Matched block fit"])
            self.assertEqual(len(set(names.values())), 7)
