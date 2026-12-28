"""Matched effective weight changes on either side of a physical channel cut."""

import unittest

import torch

import gate_trial
import layer_reserve
import state_tools
import state_transfer
import work_orientation as o


class Orientation(unittest.TestCase):
    def test_actual_product(self):
        gen = torch.Generator().manual_seed(55)
        a, d, b = (
            torch.randn(*s, generator=gen, dtype=torch.double)
            for s in [(3, 81), (3, 81), (11, 3)]
        )
        b[:, 1] *= 9
        d[1, :] *= 0.1
        y = o.attenuate(a, d, b)
        self.assertAlmostEqual(o.energy(a, b), ((b @ a) ** 2).sum().item())
        torch.testing.assert_close((b @ (y - a)).norm(), (b @ d).norm())
        self.assertRaises(ValueError, o.attenuate, a, -a, b)

    def test_orthogonal_change_and_exact_gather(self):
        gen = torch.Generator().manual_seed(299)
        ids = torch.randperm(1024, generator=gen)[:684]
        a, d, b = (
            torch.randn(*s, generator=gen).half()
            for s in [(4, 1024), (4, 1024), (23, 4)]
        )
        inactive = torch.ones(1024, dtype=torch.bool)
        inactive[ids] = False
        a[:, inactive] = 0
        a[-1] = a[0]
        t = (a + d / 5).half()
        edits, stats = o.compare([(a, b)], [(t, b)], [(a[:, ids], b)], [ids])
        self.assertEqual(set(stats), {*o.f.ORIENT, "delta-intact-full"})
        self.assertTrue(torch.equal(edits["work-cut-full"][0][0], t[:, ids]))
        alt = edits["work-intact-rotate"][0][0]
        self.assertTrue(torch.equal(edits["work-cut-rotate"][0][0], alt[:, ids]))
        for mask in (ids, inactive):
            x, y, z = (v[:, mask].double() for v in (a, t, alt))
            torch.testing.assert_close((y @ y.T), (z @ z.T), rtol=0.002, atol=0.02)
            torch.testing.assert_close((x @ y.T), (x @ z.T), rtol=0.002, atol=0.02)
            self.assertGreater((y - z).norm(), (x - y).norm())
        for k, pairs in edits.items():
            self.assertTrue(torch.equal(pairs[0][1], b))
            self.assertLess(o.summary(stats[k])[2], 0.001)
        self.assertRaises(
            ValueError, o.compare, [(a, b)], [(t, -b)], [(a[:, ids], b)], [ids]
        )
        self.assertRaises(
            ValueError, o.compare, [(a, b)], [(t, b)], [(a[:, ids] + 1, b)], [ids]
        )
        self.assertRaises(ValueError, o.rotate, a, d, torch.tensor([1, 1]), gen)

    def test_deployed_files(self):
        for k in o.f.ORIENT:
            base = o.f.model(k)
            self.assertEqual(o.f.receipt(k), o.DONE)
            self.assertIn(k, gate_trial.FILES)
            self.assertIn(k, state_transfer.WORK)
            self.assertEqual(state_tools.adapter_files(k), (base, o.f.path(k)))
            self.assertEqual(layer_reserve.adapter_base(k), base)
            self.assertIn(o.DONE, next(layer_reserve.jobs((k,))).requires)
            self.assertIn(o.DONE, next(state_tools.jobs("direct", (k,))).requires)

    def test_mask_changes_only_the_removed_columns(self):
        import work_mask as m

        a = torch.arange(18.0).reshape(3, 6)
        b = torch.eye(3)
        ids = torch.tensor([2, 1, 4])
        small = a[:, ids]
        out, removed = m.mask([(a, b)], [(small, b)], [ids])
        self.assertTrue(torch.equal(out[0][0][:, ids], small))
        self.assertFalse(out[0][0][:, [0, 3, 5]].count_nonzero())
        self.assertAlmostEqual(
            removed, (a[:, [0, 3, 5]].double().norm() / a.double().norm()).item() ** 2
        )
        self.assertRaises(ValueError, m.mask, [(a, b)], [(small + 1, b)], [ids])
        self.assertRaises(ValueError, m.mask, [(a, b)], [(small, -b)], [ids])
        for k in m.SOURCES:
            self.assertEqual(m.f.receipt(k), m.DONE)
            self.assertIn(m.DONE, next(state_tools.jobs("direct", (k,))).requires)

    def test_same_first_call(self):
        import card_order_report as c

        qs = [
            {"uid": str(i), "name": "n", "month": "mo", "condition": "other"}
            for i in range(4)
        ]

        def seq(s):
            return [
                {
                    "uid": str(i),
                    "actions": [
                        ["facts", "n" if a != "x" else "different", 1],
                        ["web" if a == "w" else "answer", "mo", 1],
                    ],
                }
                for i, a in enumerate(s)
            ]

        wide, masked, narrow = seq("wwxw"), seq("wxaw"), seq("awax")
        self.assertEqual(c.next_counts(qs, wide, narrow, "other"), (4, 2, 1, 0))
        self.assertEqual(
            c.triple(qs, wide, masked, narrow, "other"), [4, 2, 2, 1, 1, 1, 0]
        )
        self.assertRaises(ValueError, c.triple, qs, wide[::-1], masked, narrow, "other")
        self.assertRaises(ValueError, c.next_counts, qs, wide, narrow[::-1], "other")
