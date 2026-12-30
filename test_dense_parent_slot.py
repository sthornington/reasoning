import unittest
from copy import deepcopy

import dense_parent_slot_report as r

u = r.u


class ParentSlot(unittest.TestCase):
    def test_frozen_row_and_column_only(self):
        import torch

        manual = torch.Generator().manual_seed(511)

        def pair():
            return torch.randn(4, 11, generator=manual), torch.randn(
                7, 4, generator=manual
            )

        cut = pair()
        cut[0][-1].zero_()
        x, y = donor = pair()
        a, b = u.transplant(cut, donor)
        self.assertTrue(torch.equal(a[:-1], cut[0][:-1]))
        self.assertTrue(torch.equal(b[:, :-1], cut[1][:, :-1]))
        self.assertTrue(torch.equal(a[-1], x[-1]))
        self.assertTrue(torch.equal(b[:, -1], y[:, -1]))
        torch.testing.assert_close(b @ a - cut[1] @ cut[0], y[:, -1:] @ x[-1:])
        self.assertEqual(cut[0][-1].count_nonzero(), 0)
        with self.assertRaises(ValueError):
            u.transplant(donor, donor)
        with self.assertRaises(ValueError):
            u.transplant(cut, cut)
        y[1, -1] = float("nan")
        with self.assertRaises(ValueError):
            u.transplant(cut, donor)

    def test_paired_events(self):
        self.assertEqual(
            r.comparison({1, 2, 3, 4}, {1, 2}, {2, 3, 5}, {2, 3, 4, 5}),
            [4, 4, 3, 1, 2, 1, 1, 1],
        )

    def test_native_counts(self):
        data = {k: {a: [3, 5, 2] for a in u.ARMS} for k in u.w.SPLITS}
        rows = [x for x in r.openings(data) if x.startswith("|")]
        self.assertEqual(len(rows), 17)
        self.assertEqual(len({x.count("|") for x in rows}), 1)
        for counts in ([3, 8, 2], [3, 5, 250], [6, 5, 2]):
            bad = deepcopy(data)
            bad["end"][u.m.NEW] = counts
            with self.assertRaises(ValueError):
                u.verify_counts(bad)

    def test_registration(self):
        jobs = list(u.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 9)
        self.assertEqual(len({j.key for j in jobs}), 9)
        self.assertIn(u.prior.path(u.m.NEW, u.PANEL), jobs[0].requires)
        self.assertIn(u.PLAN, jobs[1].requires)
        for i in range(3):
            self.assertIn(jobs[i + 2].marker, jobs[5].requires)
            self.assertIn(jobs[5].marker, jobs[i + 6].requires)
            self.assertIn(jobs[i + 2].marker, jobs[i + 6].requires)
        with self.assertRaises(ValueError):
            u.marker(u.RESET, u.PANEL)
        with self.assertRaises(ValueError):
            u.adapter("unknown")
