"""Independent algebra, zero features and deployment dependencies for the refits."""

import unittest

import torch

import projection_refit as r


class Refit(unittest.TestCase):
    def test_same_as_primal_on_intact_channels(self):
        rng = torch.Generator().manual_seed(97723)
        for observations, features in ((17, 36), (43, 24)):
            x = torch.randn(observations, features, generator=rng)
            x[:, 0] = 0
            w = torch.randn(7, features, generator=rng)
            drop = [1, 3]
            idx = r.fixed_inputs(torch.arange(features)[None], drop, 4).flatten()
            expected = r.core.recover(w, x.T @ x, idx, r.RIDGE)
            y = x @ w.T
            kept = x[:, idx]
            before = w[:, idx]
            current = kept.roll(1, 0)
            a = r.project("refrozen", before, kept, current, y)
            b = r.project("reflow", before, kept, current, y)
            c = r.project("recode", before, kept, current, y)
            torch.testing.assert_close(a, expected, atol=0.0002, rtol=0.0002)
            self.assertLess((y - current @ b.T).norm(), (y - current @ a.T).norm())
            self.assertLess((y - kept @ a.T).norm(), (y - kept @ c.T).norm())
            self.assertTrue(torch.equal(a[:, 0], c[:, 0]))
            self.assertTrue(torch.equal(c, before))
            self.assertRaises(ValueError, r.project, "bad", before, kept, current, y)
            self.assertRaises(ValueError, r.fit, kept, w, y)
            self.assertRaises(ValueError, r.fit, kept, before, y, 0)
            self.assertTrue(torch.equal(r.fit(kept * 0, before, y), before))

    def test_dependencies(self):
        import campaign

        jobs = list(campaign.plan())
        pos = {j.key: i for i, j in enumerate(jobs)}
        self.assertEqual(len(jobs), len(pos))
        for n in r.t.WIDTHS:
            job = r.job(n)
            for key in r.keys(n):
                self.assertEqual(r.t.receipt(key), job.marker)
                for kind in (
                    "state-tool-direct-",
                    "independent-direct-",
                    "layer-reserve-",
                    "independent-deliberating-",
                ):
                    test = jobs[pos[kind + key]]
                    prior = (
                        jobs[pos["state-tool-direct-" + key]]
                        if kind.startswith("independent-")
                        else job
                    )
                    self.assertIn(prior.marker, test.requires)
                    self.assertLess(pos[prior.key], pos[test.key])
                    self.assertLess(pos[job.key], pos[test.key])

    def test_widths_match_same_reference(self):
        import refit_report as report

        def record(error, reference=1.0):
            return [error**2] * 32, [reference] * 32

        small = [record(2), record(3)]
        wide = [record(2), record(1)]
        for d in report.interaction(small, wide):
            self.assertAlmostEqual(d, 2.0)
        for d in report.interaction(wide, small):
            self.assertAlmostEqual(d, -2.0)
        self.assertRaises(
            ValueError, report.interaction, small, [record(2), record(1, 2)]
        )
