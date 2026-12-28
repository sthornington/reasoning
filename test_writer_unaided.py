"""Protect earlier gains and recheck the frozen autonomous panels."""

import unittest

import writer_unaided as u


class Unaided(unittest.TestCase):
    def test_net_gain_hides_loss(self):
        self.assertEqual(
            u.compare({1, 2, 3, 4}, {1, 2, 5}, {2, 3, 4, 6}), (4, 4, 3, 1, 2, 1)
        )
        with self.assertRaises(ValueError):
            u.marker("quiet", "main")

    def test_campaign(self):
        import campaign

        plan = list(campaign.plan())
        pos = {w.marker: i for i, w in enumerate(plan)}
        jobs = list(u.jobs())
        self.assertEqual(len(plan), len(pos))
        self.assertEqual(len(jobs), 4)
        for w in jobs:
            self.assertEqual(plan[pos[w.marker]], w)
            for path in w.requires:
                self.assertLess(pos[path], pos[w.marker])
