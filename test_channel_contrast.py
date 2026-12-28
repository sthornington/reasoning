"""Counterfactual pairing, direct deletion, and independent behavior checks."""

import unittest

import torch

import campaign
import capacity_live as live
import channel_contrast as c


class TestContrast(unittest.TestCase):
    def test_partners_and_marginals(self):
        ordinary = torch.arange(136 * 16).view(-1, 1)
        start = 1000 + torch.arange(64).view(-1, 1)
        for rotated in (False, True):
            raw, early, late, tools = c.groups(ordinary, start, rotated)
            self.assertIs(raw, ordinary)
            last = ordinary[15::16]
            for a, changes in ((start, early), (last[:64], late)):
                partners = a[::2] - changes
                self.assertEqual(
                    sorted(partners.flatten().tolist()), a[1::2].flatten().tolist()
                )
                for i, v in enumerate(partners):
                    actual = i // 4 * 4 + (i + rotated) % 4
                    self.assertEqual(int(v), int(a[actual * 2 + 1]))
            for i, diff in enumerate(tools):
                right = 88 + i // 24 * 24 + (i + 2 * rotated) % 24
                self.assertEqual(int(diff), int(last[64 + i] - last[right]))

    def test_exchanges_predict_recomputed_losses(self):
        rng = torch.Generator().manual_seed(734)
        a, b, w = (
            torch.randn((n, 32), generator=rng, dtype=torch.float64)
            for n in (136 * 16, 64, 12)
        )
        # Correlate adjacent channel pairs with opposing output directions.
        for x in (a, b):
            x[:, 1::2] += x[:, ::2] * 0.95
        w[:, 1::2] -= w[:, ::2]
        base = c.j.d.ordered_keep(
            torch.arange(32), a.square().sum(0) * w.square().sum(0), 17
        ).tolist()
        outputs = list(c.plans(a, b, w, base, base))
        self.assertEqual(len(outputs), 2)
        for rotated, (idx, details) in enumerate(outputs):
            self.assertEqual(c.j.replay(base, details["steps"], 32), idx.tolist())
            self.assertEqual(details["joint"], [1.0] * 4)
            self.assertTrue(details["steps"])
            self.assertLess(details["final"], 2)

            def ratio(x, idx=idx):
                def residual(kept):
                    return ((x @ w.T - x[:, kept] @ w[:, kept].T) ** 2).sum().item()

                return residual(idx) / residual(base)

            for mode, key in ((False, "matched"), (rotated, "fitted")):
                for x, value in zip(c.groups(a, b, mode), details[key], strict=True):
                    self.assertAlmostEqual(ratio(x), value)
        with self.assertRaises(ValueError):
            list(c.plans(a, b, w, base[::-1], base))

    def test_all_panels_follow_selection(self):
        plan = list(campaign.plan())
        self.assertEqual(set(c.m.CONTRAST), set(c.GROUP))
        for n, source in c.SOURCES.items():
            task = c.job(n)
            self.assertEqual(plan.count(task), 1)
            self.assertEqual(task.requires, (source.DONE,))
            self.assertLess(plan.index(source.job()), plan.index(task))
            for panel in live.PANELS:
                for trial in live.jobs(panel, c.keys(n)):
                    self.assertIn(c.marker(n), trial.requires)
                    self.assertEqual(plan.count(trial), 1)
                    self.assertLess(plan.index(task), plan.index(trial))
