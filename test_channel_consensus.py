"""Independent calibration, scale integrity and swapped corrections."""

import unittest

import numpy as np
import torch

import campaign
import capacity_live
import capacity_report
import channel_consensus as m


class Consensus(unittest.TestCase):
    def test_change_is_lower_error_on_the_same_layer_or_premise(self):
        doc = {"local": [[5, 2, 7, 20]] * 26, "losses": list(range(32))}
        a, b = m.changes(doc, [8] * 32)
        self.assertEqual(a, [3] * 26)
        self.assertEqual(b, list(range(8, -24, -1)))
        self.assertRaises(ValueError, m.changes, doc, [1] * 31)

    def test_swap_cost_uses_unedited_error_and_counts_strict_wins(self):
        layers = [[250000, 10, 13, 1], [750000, 10, 9, 2], [0, 8, 8, 2]]
        self.assertEqual(m.swap_effect(layers), ["+2.00", 1])
        self.assertRaises(ValueError, m.swap_effect, [[0, 10, 11, 2]])

    def test_keep_common_part_only_match_energy_and_rotate_within_row(self):
        a = 1 + torch.tensor(
            [[0.1, 0.5, 0.4, -0.3], [0.0, 0.2, -0.2, -0.1], [0.3, 0.0, -0.5, 0.0]]
        )
        b = 1 + torch.tensor(
            [[0.4, -0.5, 0.1, -0.5], [-0.1, -0.2, 0.2, 0.0], [0.1, 0.3, 0.1, -0.2]]
        )
        out = m.combine(a, b)
        d = out["agree"] - 1
        torch.testing.assert_close(
            d,
            torch.tensor(
                [[0.1, 0.0, 0.1, -0.3], [0.0, 0.0, 0.0, 0.0], [0.1, 0.0, 0.0, 0.0]]
            ),
        )
        torch.testing.assert_close(out["roll"] - 1, d.roll(2, 1))
        for v in out.values():
            torch.testing.assert_close((v - 1).norm(dim=1), d.norm(dim=1))
        self.assertTrue(torch.equal(out["mean"][1], torch.ones(4)))
        self.assertRaises(ValueError, m.combine, a[:, 1:], b)
        self.assertRaises(ValueError, m.combine, a * 2, b)
        self.assertRaises(ValueError, m.combine, a, b * torch.nan)

    def test_conflicting_domain_residual_is_excluded(self):
        x = torch.zeros(8, 513)
        x[:, 0] = torch.tensor([1.0, 0.0, -1.0, 0.0] * 2)
        x[:, 256] = torch.tensor([0.0, 1.0, 0.0, -1.0] * 2)
        x[:, 512] = 0.25 * x[:, 0] + 0.5 * x[:, 256]
        x[4:, 512] -= x[4:, 256]
        w = torch.zeros(1, 513)
        w[:, [0, 256, 512]] = 1
        out = m.fit(x, w, torch.arange(512), w[:, :512], 4)
        torch.testing.assert_close(out["agree"], torch.tensor([[1.2, 1.0]]))
        self.assertRaises(ValueError, m.fit, x, w, torch.arange(512), w[:, :512], 8)

    def test_only_two_scale_bytes_may_change(self):
        a = np.zeros((3, 220), dtype=np.uint8)
        a.reshape(-1, 110)[:, 108:].view("<f2")[:] = 1.0
        gain = np.full((3, 2), 1.25, dtype="f4")
        b = m.pg.replace_scales(a, gain)
        self.assertEqual(m.verify_bytes(a, b, gain), 6)
        for offset in (0, 107, 108, 109):
            q = b.copy()
            q[1, offset] ^= 1
            self.assertRaises(ValueError, m.verify_bytes, a, q, gain)

    def test_swap_preserves_recipient_and_reverses_correction(self):
        x = torch.tensor([[1.0, 2.0], [-1.0, 4.0], [2.0, 8.0], [-2.0, 16.0]])
        full = torch.tensor([[1.0, 1.0]])
        cut = torch.tensor([[0.0, 1.0]])
        self.assertEqual(
            m.local(x, full, torch.arange(2), cut, full),
            [10.0, 0.0, 40.0, float((x @ full.T).square().sum())],
        )
        self.assertRaises(ValueError, m.local, x[:-1], full, torch.arange(2), cut, full)

    def test_real_file_dependencies_and_controls_at_both_widths(self):
        jobs = list(campaign.plan())
        for n in m.slots.SIZES:
            fit = m.job(n)
            self.assertEqual(jobs.count(fit), 1)
            self.assertLess(jobs.index(m.slots.job(n)), jobs.index(fit))
            refs = capacity_report.CONTROLS[m.key(n, "agree")]
            self.assertIn(m.slots.key(n, "anchor"), refs)
            for method in m.METHODS:
                k = m.key(n, method)
                if method != "agree":
                    self.assertIn(k, refs)
                for mode in ("fresh", "direct", "repeat", "main"):
                    (job,) = capacity_live.jobs(mode, [k])
                    self.assertIn(fit.marker, job.requires)
                    self.assertEqual(jobs.count(job), 1)
                    self.assertGreater(jobs.index(job), jobs.index(fit))
        self.assertRaises(ValueError, m.key, 24, "unknown")
        self.assertRaises(ValueError, m.done, 21)
