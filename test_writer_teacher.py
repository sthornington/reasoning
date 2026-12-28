"""Test matched budgets, destinations and controls in the teacher swap."""

import unittest

import torch

import writer_teacher as y


class Replication(unittest.TestCase):
    def test_training_normalizer_and_signs(self):
        w = y.w
        guide = torch.tensor([[[0.7, 0.3]]]).expand(w.FIT + 2 * w.HOLD, 1, 2)
        partner = 1 - guide
        partner[w.FIT :] = float("nan")
        funcs, power = y.objectives(24, {"guide": guide, "partner": partner})
        self.assertAlmostEqual(power, (0.7**0.5 - 0.3**0.5) ** 2 * 2)
        self.assertEqual(list(funcs), y.keys(24))
        ordinary, *signed = funcs.values()
        self.assertIsNone(ordinary)
        for f, sign in zip(signed, (1, 0, -1), strict=True):
            self.assertIs(f.func, y.d.objective)
            self.assertEqual(f.keywords["sign"], sign)
            self.assertEqual(len(f.keywords["other"]), w.FIT)
            self.assertEqual(f.keywords["normalizer"], power)

    def test_plan(self):
        import campaign

        plan = list(campaign.plan())
        jobs = {j.key: j for j in plan}
        pos = {j.key: i for i, j in enumerate(plan)}
        self.assertEqual(len(jobs), len(plan))
        for n in y.t.WIDTHS:
            job = y.job(n)
            self.assertEqual(job, jobs[job.key])
            self.assertEqual(job.requires, (y.d.marker(n),))
            self.assertLess(pos[y.d.job(n).key], pos[job.key])
            self.assertEqual([y.t.role(k)[1] for k in y.keys(n)], list(y.t.EIGHT))
            for k in y.keys(n):
                self.assertEqual(y.t.receipt(k), job.marker)
                for prefix in (
                    "layer-reserve-",
                    "state-tool-direct-",
                    "work-repeat-",
                    "independent-direct-",
                    "independent-deliberating-",
                ):
                    self.assertLess(pos[job.key], pos[prefix + k])
                    if prefix in ("layer-reserve-", "state-tool-direct-"):
                        self.assertIn(job.marker, jobs[prefix + k].requires)
