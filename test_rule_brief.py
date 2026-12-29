import unittest

import campaign
import rule_brief as b


class Brief(unittest.TestCase):
    def test_exact_puzzle_and_same_work_opening(self):
        system = [1, 17] + [5] * 13
        body = [18, 3, 711, 4, 34]
        direct = system + [10] + body + [35, 6566, 1058]
        long = system + [11] * 122 + body
        self.assertEqual(b.opened(direct, long), direct[:-3])
        self.assertRaises(ValueError, b.opened, direct, long[:-3] + [700, 4, 34])
        self.assertRaises(ValueError, b.opened, direct[:-1], long)
        self.assertRaises(ValueError, b.opened, direct, [99] + long[1:])

    def test_repeat_has_identical_budget_and_source(self):
        jobs = list(campaign.plan())
        for label in b.PANELS:
            prior = b.d.job(label)
            current = b.job(label)
            self.assertIn(prior.marker, current.requires)
            self.assertEqual(jobs.count(current), 1)
            self.assertLess(jobs.index(prior), jobs.index(current))
            self.assertIn(b.t.PANELS[label].INPUTS, current.requires)
