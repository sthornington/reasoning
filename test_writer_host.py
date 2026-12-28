"""Matched physical swaps, complement controls and attribution."""

import unittest

import writer_host as v


class Host(unittest.TestCase):
    def test_balanced(self):
        counts = [
            1,
            5,
            5,
            3,
            4,
            3,
            3,
            5,
            5,
            3,
            3,
            2,
            5,
            4,
            3,
            1,
            1,
            2,
            5,
            4,
            2,
            3,
            3,
            4,
            2,
            1,
        ]
        chosen = [17, 20, 22, 24]
        sites = v.choose(counts, list(range(26)), chosen)
        self.assertEqual(sites["depth"], [15, 21, 23, 25])
        self.assertEqual(len(set(map(tuple, sites.values()))), 4)
        for arm in v.NAMES:
            ids = v.layers(sites, arm)
            rest = v.layers(sites, arm + "-out")
            self.assertEqual(len(ids), 4)
            self.assertEqual(sum(counts[i] for i in ids), 9)
            self.assertEqual(sorted(ids + rest), list(range(26)))
            if arm != "scan":
                self.assertFalse(set(chosen) & set(ids))
        with self.assertRaises(ValueError):
            v.choose([1] * 8, [1] * 8, list(range(4)))

    def test_missing_and_shared(self):
        self.assertEqual(
            v.effects({1, 2, 3, 4}, {3, 4, 5}, {2, 3, 5}, {3, 4}), [2, 1, 2, 1, 0, 2]
        )
        self.assertEqual(v.effects({1}, {2}, {1}, {2}), [1, 1, 1, 0, 0, 0])

    def test_graph(self):
        import campaign

        plan = list(campaign.plan())
        pos = {job.marker: i for i, job in enumerate(plan)}
        self.assertEqual(len(plan), len(pos))
        jobs = [v.mapping()]
        for mode, catalog in (
            ("direct", "independent"),
            ("direct", "first"),
            ("deliberating", "independent"),
        ):
            jobs.extend(v.jobs(mode, catalog))
        self.assertEqual(len(jobs), 25)
        for job in jobs:
            self.assertEqual(plan[pos[job.marker]], job)
            for marker in job.requires:
                self.assertLess(pos[marker], pos[job.marker])
