"""Check correction signs, packed scale bytes and physical job dependencies."""

import unittest

import numpy as np
import torch

import packed_gain as p


class Packed(unittest.TestCase):
    def test_shared_teacher_outcomes(self):
        counts = p.t.shared_changes(
            set(range(7)), {1, 2, 3, 9}, {1, 3, 4, 8}, {1, 4, 5, 8}
        )
        self.assertEqual(counts, [1, 1, 2, 1, 2])

    def test_regression_and_control(self):
        # Four orthogonal surviving blocks with unequal signed missing contributions.
        x = torch.eye(4)[:, :, None].expand(4, 4, 2)
        coeff = torch.tensor([[0.12, -0.22, 0.3, -0.25], [-0.1, 0.22, -0.24, 0.26]])
        deleted = (x * coeff.T[:, None, :]).sum(0)
        parts = torch.cat((x, deleted[None]))
        fit = p.gain_fit(parts, [4])
        torch.testing.assert_close(fit["block"], 1 + coeff / (1 + p.RIDGE))
        torch.testing.assert_close(
            fit["row"], 1 + coeff.mean(1, keepdim=True).expand_as(coeff) / (1 + p.RIDGE)
        )
        torch.testing.assert_close(fit["shift"], fit["block"].roll(2, 1))
        errors = {
            k: torch.linalg.norm(((v.T[:, None, :] - 1) * x).sum(0) - deleted)
            for k, v in fit.items()
        }
        self.assertLess(errors["block"], errors["shift"])
        self.assertLess(errors["block"], errors["row"])
        for z in p.gain_fit(torch.zeros_like(parts), [2]).values():
            self.assertTrue(torch.equal(z, torch.ones_like(z)))
        self.assertRaises(ValueError, p.gain_fit, parts, [0, 0])

    def test_binary_scale_write(self):
        rng = np.random.default_rng(93006)
        data = rng.integers(0, 256, (1, 1, 5, 330), dtype="u1")
        blocks = data.reshape(5, 3, 110)
        d = blocks[:, :, 108:].view("<f2")[:, :, 0]
        d[:] = rng.uniform(-0.001, 0.001, (5, 3))
        frozen = data.copy()
        mult = rng.uniform(0.5, 1.5, (5, 3)).astype("f4")
        edited = p.replace_scales(data, mult).reshape(5, 3, 110)
        np.testing.assert_array_equal(data, frozen)
        np.testing.assert_array_equal(edited[:, :, :108], blocks[:, :, :108])
        np.testing.assert_array_equal(
            edited[:, :, 108:].view("<f2")[:, :, 0], (d * mult).astype("<f2")
        )
        self.assertRaises(ValueError, p.replace_scales, data, mult[:2])
        self.assertRaises(ValueError, p.replace_scales, data, mult * 4)

    def test_local_measure_and_samples(self):
        ends = torch.tensor([15, 32, 71])
        i, j = p.sample_points(ends)
        self.assertTrue(torch.equal(j[15::16], ends))
        self.assertEqual(len(set(zip(i.tolist(), j.tolist()))), 48)
        self.assertTrue((j <= ends[i]).all())
        self.assertRaises(ValueError, p.sample_points, ends, 17)
        x = torch.eye(6)
        w = torch.arange(18.0).reshape(3, 6)
        other = torch.cat([w[:, :2], w[:, 4:]], 1)
        self.assertEqual(
            p.local_error(x, w, other, [1], 2),
            [float((w[:, 2:4] ** 2).sum()), float((w**2).sum())],
        )

    def test_queue(self):
        import campaign
        import gate_trial
        import layer_reserve
        import state_tools
        import work_repeat

        jobs = list(campaign.plan())
        pos = {v.key: i for i, v in enumerate(jobs)}
        self.assertEqual(len(jobs), len(pos))
        for n in p.t.WIDTHS:
            self.assertEqual(p.job(n).requires, (p.t.marker(n),))
            for k in p.keys(n):
                self.assertEqual(p.t.receipt(k), p.marker(n))
                self.assertIn(k, gate_trial.FILES)
                self.assertIn(k, work_repeat.FILES)
                for job in (*state_tools.jobs("direct", [k]), *layer_reserve.jobs([k])):
                    self.assertIn(p.marker(n), job.requires)
                    self.assertLess(pos[p.job(n).key], pos[job.key])
                self.assertLess(pos["layer-reserve-" + k], pos["work-repeat-" + k])
