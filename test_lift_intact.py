"""Tests for moving learned adapter columns across a physical deletion map."""

import unittest
from unittest.mock import patch

import lift_intact as l
import lift_report as report


class Lift(unittest.TestCase):
    def test_linear_update_at_original_coordinates(self):
        import torch

        rng = torch.Generator().manual_seed(148)
        x = torch.randn(19, 72, generator=rng)
        idx = torch.randperm(72, generator=rng)[:48].sort().values
        a = torch.randn(8, 48, generator=rng).half()
        b = torch.randn(17, 8, generator=rng).half()
        target = x[:, idx] @ a.float().T @ b.float().T
        for k in l.FILES:
            ((left, right),) = l.lift(k, [(a, b)], [idx], width=x.shape[1])
            self.assertEqual(left.shape, (8, 72))
            self.assertEqual(left.count_nonzero(), a.count_nonzero())
            self.assertEqual(
                left[:, idx].sort().values.tolist(), a.sort().values.tolist()
            )
            got = x @ left.float().T @ right.float().T
            if k == "lift-shuffle":
                self.assertGreater((got - target).norm(), 1)
                ((rep, _),) = l.lift(k, [(a, b)], [idx], width=72)
                torch.testing.assert_close(left, rep, atol=0, rtol=0)
            else:
                expected = target if k != "lift-half" else target / 2
                torch.testing.assert_close(got, expected, atol=2e-5, rtol=1e-4)
        self.assertRaises(ValueError, l.lift, "lift-half", [(a, b)], [idx], width=17)
        self.assertRaises(ValueError, l.path, "not-an-arm")

    def test_layer_identity_and_boundaries(self):
        drops = list(range(l.cut.COUNT - l.cut.KEEP - 1)) + [l.cut.COUNT - 1]
        fake = {"records": [{l.DONOR: {"drop": drops}}] * l.cut.f.N}
        with patch.object(l, "read", return_value=fake):
            ids = l.indices(0)
            self.assertEqual(
                ids.tolist(),
                list(range((len(drops) - 1) * 256, (l.cut.COUNT - 1) * 256)),
            )
            self.assertRaises(ValueError, l.indices, -1)
            self.assertRaises(ValueError, l.indices, l.cut.f.N)

    def test_losses_and_recoveries_are_distinct_sets(self):
        gold = {0, 1, 2, 3}
        old = {0, 2, 4}
        new = {0, 1, 5}
        self.assertEqual(report.retention(gold, old, new), (3, 2, 2, 2, 1, 1))
        self.assertEqual(report.retention(gold, old, old), (3, 2, 2, 0, 0, 0))

    def test_runtime_paths_and_queue(self):
        import campaign
        import digit_unaided as u
        import layer_reserve as z
        import state_tools as tools
        import state_transfer as t

        plan = {job.marker: job for job in campaign.plan()}
        self.assertEqual(l.RECIPIENT, z.t.INTACT)
        self.assertEqual(l.DONOR, z.t.BASE)
        for k in l.FILES:
            self.assertEqual(z.adapter_base(k), l.MODEL)
            self.assertEqual(tools.adapter_files(k), (l.MODEL, l.path(k)))
            self.assertIn(l.DONE, plan[z.marker(k)].requires)
            self.assertIn(l.DONE, plan[tools.marker(k, "direct")].requires)
            if k in l.PRIMARY:
                self.assertIn(z.marker(k), plan[u.marker(k)].requires)
                self.assertIn(z.marker(k), plan[t.marker(k)].requires)
