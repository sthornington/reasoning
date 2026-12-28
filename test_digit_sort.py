"""Check matched selections, linked permutations, and publication races."""

import tempfile
import unittest
from pathlib import Path

import digit_sort as s
import inquiry_report as reporting


class Sort(unittest.TestCase):
    def test_novel_split_and_frozen_calibration(self):
        rows = s.panel()
        self.assertEqual(rows[:400], s.f.cases()[:400])
        self.assertEqual(len({q[0] for q in rows}), 800)
        self.assertEqual(set(s.ARMS), {"shared", "matched", "energy", "random"})

    def test_cross_operation_order_and_matched_activity(self):
        import torch

        rng = torch.Generator().manual_seed(971)
        y = torch.arange(400) % 10
        x = torch.randn((400, 240), generator=rng)
        x[:, 8] = y
        x[:, 9] = y
        x[100:200, 9] *= -1
        x[300:, 9] *= -1
        x[:, 11] = 100
        vals = s.orderings(x, y, torch.ones(240), 80)
        self.assertEqual(int(vals["shared"][0]), 8)
        self.assertEqual(int(vals["shared"][-1]), 9)
        self.assertEqual(int(vals["energy"][0]), 11)
        bins = vals["energy"].argsort() // s.BIN
        self.assertTrue(torch.equal(bins[vals["shared"]], bins[vals["matched"]]))
        for ids in vals.values():
            self.assertEqual(sorted(ids.tolist()), list(range(240)))
        self.assertRaises(ValueError, s.orderings, x[:-1], y, torch.ones(240), 80)

    def test_permutation_and_slice_preserve_adapter_indices(self):
        import torch
        import torch.nn.functional as F

        rng = torch.Generator().manual_seed(998)

        def sample(n, m):
            return torch.randn((n, m), generator=rng)

        w = (sample(16, 5), sample(16, 5), sample(5, 16))
        pair = (sample(3, 16), sample(5, 3))
        x = sample(30, 5)
        perm = torch.randperm(16, generator=rng)
        base = s.c.components(x, w, F.silu)["product"]
        for ids in (perm, perm[:6]):
            new, ad = s.gather(w, pair, ids)
            out = s.c.response(s.c.components(x, new, F.silu), new, ad)
            torch.testing.assert_close(
                out, base[:, ids] @ s.effective(w, pair)[:, ids].T, rtol=1e-4, atol=2e-5
            )
        self.assertRaises(ValueError, s.gather, w, pair, torch.tensor([0, 0]))

    def test_compensation_matches_primal(self):
        import torch

        rng = torch.Generator().manual_seed(883)
        x = torch.randn((12, 18), generator=rng)
        y = torch.randn((12, 5), generator=rng)
        lam = s.RIDGE * x.square().sum() / len(x)
        expected = torch.linalg.solve(x.T @ x + lam * torch.eye(18), x.T @ y).T
        torch.testing.assert_close(s.compensate(x, y), expected)
        self.assertRaises(ValueError, s.compensate, torch.zeros_like(x), y)


class ReportRefresh(unittest.TestCase):
    def test_only_replace_pages_from_current_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "reports").mkdir()
            old = reporting.versions(root)
            reporting.save_refresh(root, old, {"cognition": "current"})
            self.assertRaises(
                SystemExit, reporting.save_refresh, root, old, {"cognition": "stale"}
            )
            latest = reporting.versions(root)
            (root / "digit_report.py").write_text("# update")
            self.assertRaises(
                SystemExit,
                reporting.save_refresh,
                root,
                latest,
                {"cognition": "also stale"},
            )
            self.assertEqual((root / "reports/cognition.md").read_text(), "current")
            self.assertEqual(list((root / "reports").glob("*.partial")), [])
