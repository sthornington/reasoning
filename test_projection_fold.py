import unittest

import torch

import projection_fold as p


class ProtectedReduction(unittest.TestCase):
    def test_matched_crossing(self):
        ids = [[1, 6, 5, 3, 2, 7, 4, 0], list(range(8))]
        plans = p.select(ids, 4, 2)
        self.assertEqual(plans["fold-protect"], [[1, 3, 5, 6], [0, 1, 2, 3]])
        self.assertEqual(plans["fold-low"], plans["fold-protect"])
        self.assertEqual(plans, p.select(ids, 4, 2))
        for arm in plans.values():
            for group in arm:
                self.assertEqual(group, sorted(set(group)))
                self.assertEqual(len(group), 4)
        self.assertEqual(sum(j >= 4 for j in plans["fold-random"][0]), 2)
        self.assertEqual(plans["fold-random"][1], list(range(4)))
        self.assertRaises(ValueError, p.select, ids, 2, 2)
        self.assertRaises(ValueError, p.select, [[2, 3, 1, 1]], 3, 1)

    def test_rank_and_separate_measurement(self):
        a = torch.diag(torch.tensor([4.0, 2.0, 1.0]))
        x = torch.eye(3)
        low, fraction = p.project(a, x, x, 1)
        self.assertTrue(torch.allclose(low, torch.diag(torch.tensor([4.0, 0.0, 0.0]))))
        self.assertAlmostEqual(fraction, 16 / 21)
        b, frac = p.project(a, x, x[1:], 1)
        self.assertTrue(torch.equal(b, low))
        self.assertEqual(frac, 0.0)
        self.assertRaises(ValueError, p.project, a, x, x, 3)

    def test_export_and_queue(self):
        sizes = p.budget({"bytes": 1254497184, "parameters": 2079489024})
        self.assertEqual(sizes, {"bytes": 1063762848, "parameters": 1711438848})
        jobs = list(p.jobs())
        self.assertEqual(len(jobs), 5)
        self.assertEqual(len({j.key for j in jobs}), 5)
        self.assertTrue(all(p.DONE in j.requires for j in jobs[1:]))
        for k in p.FILES:
            self.assertEqual(p.path(k), p.x.e.rev.student_file(k))
        self.assertRaises(ValueError, p.path, "fold-unknown")

    def test_scale_refit_comparison(self):
        import projection_fit

        built, *trials = projection_fit.jobs()
        self.assertEqual(len(trials), 3)
        self.assertEqual(set(p.FITS.values()), set(p.FILES) - {"fold-low"})
        self.assertTrue(all(built.marker in j.requires for j in trials))
        self.assertEqual({p.marker(k) for k in p.FITS}, {j.marker for j in trials})
        self.assertTrue(all(p.marker(k) in built.requires for k in p.FITS.values()))
