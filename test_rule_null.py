import copy
import unittest

import torch

import campaign
import rule_null as n


class InputProjection(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(113)
        self.a = torch.randn(8, 58, generator=gen, dtype=torch.double)
        self.b = torch.randn(17, 8, generator=gen, dtype=torch.double)
        self.x = torch.randn(13, 58, generator=gen, dtype=torch.double)
        self.pair = (self.a, self.b)

    def test_projection_and_equal_size_controls(self):
        x = torch.cat([self.x, self.x[:3], self.x[2:4] * 2])
        files, stats = n.project(self.pair, x)
        self.assertEqual(set(files), set(n.RANKS))
        for k, control in n.CONTROLS.items():
            self.assertEqual(stats[k]["dimension"], 13)
            self.assertEqual(stats[k]["positions"], 18)
            self.assertLess(stats[k]["response"], 1e-5)
            self.assertGreater(stats[control]["response"], 0.01)
            self.assertAlmostEqual(
                stats[k]["distance"], stats[control]["distance"], places=11
            )
            for key in (k, control):
                a, b = files[key]
                self.assertTrue(a.is_contiguous() and b.is_contiguous())
                self.assertEqual(a.shape, (n.RANKS[key], 58))
                edited = b.double() @ a.double()
                original = self.b @ self.a
                diff = float(
                    (edited - original).square().sum() / original.square().sum()
                )
                self.assertAlmostEqual(diff, stats[key]["rounded"], places=11)
                torch.testing.assert_close(
                    n.operator_parts((a, b)), torch.linalg.svdvals(edited)[: len(a)]
                )
        self.assertLess(stats[n.FULL]["distance"], stats[n.HALF]["distance"])
        trial = n.residuals(x, self.pair, files)
        for k in files:
            self.assertAlmostEqual(trial[k][0], stats[k]["response"], places=11)
        self.assertAlmostEqual(trial[n.FULL][1], 1, delta=0.002)

    def test_input_order_and_rank_invariance(self):
        a = n.project(self.pair, self.x)[1]
        b = n.project((self.a.flip(0), self.b.flip(1)), self.x.flip(0))[1]
        for k in a:
            self.assertAlmostEqual(a[k]["distance"], b[k]["distance"], places=11)
        for x in (self.x * 0, self.x * float("nan"), torch.eye(58, dtype=torch.double)):
            with self.assertRaises(ValueError):
                n.project(self.pair, x)

    def test_mismatch_is_rejected(self):
        _, info = n.project(self.pair, self.x)
        for k, key, value in [
            (n.MIRROR, "distance", 1.5),
            (n.HALF, "response", 0.2),
            (n.SMALL_MIRROR, "spectrum", float("nan")),
            (n.FULL, "dimension", 0),
        ]:
            bad = copy.deepcopy(info)
            bad[k][key] = value
            self.assertRaises(ValueError, n.verify, bad)

    def test_freeze_before_evaluation(self):
        plan = list(campaign.plan())
        job = n.job()
        self.assertEqual(plan.count(job), 1)
        self.assertIn(n.f.marker(n.PARENT), job.requires)
        self.assertNotIn(n.r.marker("teacher"), job.requires)
        self.assertNotIn(n.work.REFERENCE, job.requires)
        for k in n.RANKS:
            self.assertEqual(n.f.marker(k), job.marker)
            self.assertIn(k, n.r.rm.WORK_FILES)
            self.assertNotIn(k, n.r.TRAINED)
            self.assertEqual(plan.count(n.r.trial(k)), 1)
            jobs = [x for x in plan if x.key.endswith("-" + k)]
            self.assertEqual(len(jobs), 11 if k in (n.FULL, n.HALF) else 10)
            self.assertIn("command-starts-" + k, {t.key for t in jobs})
            self.assertTrue(all(plan.index(t) > plan.index(job) for t in jobs))
