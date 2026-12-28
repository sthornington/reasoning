"""Numerical, routing and rollback tests for answer interventions."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import answer_route as r


class AnswerRoute(unittest.TestCase):
    def test_question_and_work_contrast_is_not_the_answer(self):
        rows = [([1, 3, 8], [5, 3, 6], [9, 10, 2]), ([1, 4, 8], [5, 4, 6], [9, 11, 2])]
        panel = r.decisions(rows, strict=True)
        self.assertEqual(panel["answer"][0], ([1, 3, 8, 5, 3, 6, 35, 9], 10, 11))
        self.assertEqual(panel["copy"][1], ([1, 4, 8, 5], 4, 3))
        rows[1][2][1] = 3
        self.assertIsNone(r.decisions(rows, strict=True))
        rows[1][2][1] = 11
        rows[1][0][2] = 7
        self.assertIsNone(r.decisions(rows, strict=True))
        self.assertIsNotNone(r.decisions(rows, strict=False))

    def test_addition_and_rollback(self):
        import torch

        module = torch.nn.Identity()
        layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=module))]
        x = torch.arange(24).float().view(4, 3, 2)
        v = [torch.tensor([[1.0, 2.0], [3.0, 4.0]])]
        ends = torch.tensor([0, 1, 0, 2])
        with patch.object(r.s.n.base.core, "layers_of", return_value=layers):
            with r.add_contrast(None, (v, ends), [0], 1):
                y = torch.cat([module(x[:2]), module(x[2:])])
            expected = torch.zeros_like(x)
            expected[torch.arange(4), ends] = r.expand(v[0])
            self.assertTrue(torch.equal(y - x, expected))
            with r.add_contrast(None, (v, ends), [0], -1):
                self.assertTrue(torch.equal(module(x) - x, -expected))
            with self.assertRaises(ValueError), r.add_contrast(None, (v, ends), [0], 1):
                module(x[:2])
            self.assertFalse(module._forward_hooks)
            self.assertTrue(torch.equal(module(x), x))

    def test_rank_preserving_fit_and_sign(self):
        import torch

        rng = torch.Generator().manual_seed(87)
        a = torch.randn((2, 5), generator=rng)
        b = torch.randn((7, 2), generator=rng)
        train = torch.randn((16, 5), generator=rng)
        guards = torch.randn((12, 5), generator=rng)
        target = torch.randn((8, 7), generator=rng)
        gain = r.s.d.ALPHA / r.s.d.RANK
        parent = gain * a.T @ b.T

        def solve(sign, tgt):
            l, h = r.fit_one((a, b), train, guards, tgt, sign)
            self.assertEqual((l.shape, h.shape), (a.shape, b.shape))
            return gain * l.T @ h.T

        torch.testing.assert_close(solve(1, target * 0), parent, atol=2e-5, rtol=2e-5)
        distance = r.half_diff(train)
        mid = (train[::2] + train[1::2]) / 2
        x = torch.cat([r.WEIGHT * distance, mid, guards])
        lam = (x.T @ x).diagonal().mean() * r.RIDGE
        # Check the full constrained objective against an independent SVD solution.
        aug = torch.cat((x, lam.sqrt() * torch.eye(5)))
        for sign in (-1, 1):
            y = aug @ parent
            y[:8] += sign * r.WEIGHT * target
            q, tr = torch.linalg.qr(aug)
            u, d, v = torch.linalg.svd(q.T @ y, full_matrices=False)
            ref = torch.linalg.solve(tr, (u[:, :2] * d[:2]) @ v[:2])
            torch.testing.assert_close(solve(sign, target), ref, atol=3e-5, rtol=3e-5)

    def test_selection(self):
        scan = [
            {"aligned": {"margin": [i + 1.0]}, "reversed": {"margin": [0.0]}}
            for i in range(r.N)
        ]
        plans = r.choose(scan)
        self.assertEqual(plans["answer"], list(range(r.N - r.COUNT, r.N)))
        self.assertEqual(plans["quiet"], list(range(r.COUNT)))
        self.assertEqual(len(set().union(*plans.values())), 3 * r.COUNT)
        self.assertRaises(ValueError, r.choose, scan[:-1])

    def test_all_deployments_keep_narrow_base(self):
        import layer_reserve as z
        import state_completion as completion
        import state_tools as tools
        import state_transfer as tasks

        for k in r.FILES:
            self.assertIn(k, z.EDITS)
            self.assertEqual(z.adapter_base(k), r.b.path(r.b.BASE))
            self.assertEqual(tools.adapter_files(k), (z.adapter_base(k), r.path(k)))
            reason = next(z.jobs([k]))
            self.assertIn(r.DONE, reason.requires)
            self.assertIn(z.marker(r.PARENT), reason.requires)
            self.assertIn(reason.marker, next(tasks.trials([k])).requires)
            check = next(completion.trials([k]))
            self.assertIn(r.DONE, check.requires)
            self.assertIn(completion.marker("small"), check.requires)
            for mode in tools.MODE:
                tool = next(tools.jobs(mode, [k]))
                self.assertIn(r.DONE, tool.requires)
                self.assertIn(tools.marker(r.PARENT, mode), tool.requires)

    def test_gap_is_not_improvement(self):
        import answer_route_report as report

        def value(m):
            return {"margin": [m, m], "both": [False, False]}

        v = {"parent": value(5), "mapped": {"aligned": value(4), "reversed": value(-2)}}
        self.assertEqual(
            report.impacts(v, "mapped")[:4], ["-1.000", "-7.000", "+3.000", 2]
        )

    def test_group_retention_respects_identity(self):
        import state_transfer as t

        teacher = {"hits": {"a", "b"}, "all": {"arrival-1", "vector-2"}}
        student = {"hits": {"a", "c"}, "all": {"arrival-3", "vector-2"}}
        self.assertEqual(
            t.retention(teacher, student),
            [1, 1, 1, 1, "0 / 0", "0 / 1", "1 / 1", "0 / 0"],
        )
