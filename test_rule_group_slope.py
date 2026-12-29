"""Check causal prefix derivatives, fixed costs and deployment dependencies."""

import itertools
from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import patch

import rule_group_slope as s

try:
    import torch
except ImportError:
    torch = None


class Slope(TestCase):
    def test_joint_selection_cancels(self):
        values = [[7, -6, -1, 2, 1], [4, 3, -7, -2, 3]]
        mass = [0.25, 0.75]

        def score(ids):
            return sum(
                w * sum(row[i] for i in ids) ** 2
                for row, w in zip(values, mass, strict=True)
            )

        result = s.minimum(values, mass)
        self.assertEqual(result, [0, 1, 2])
        self.assertEqual(
            score(result), min(map(score, itertools.combinations(range(5), 3)))
        )
        self.assertEqual(s.minimum([[0] * 5], [1]), [0, 1, 2])
        self.assertRaises(ValueError, s.minimum, [[0, float("nan"), 1, 1]], [1])
        self.assertRaises(ValueError, s.minimum, [[0, 1, 2]], [1])

    def test_masks_remain_nested(self):
        w = s.weights()
        self.assertAlmostEqual(sum(w), 6.0)
        old = [[4]]
        rows = [[[1, -1, 0, 8], [9, 1, -1, 0]] for _ in w]
        with patch.object(s.b.cut, "COUNT", 5):
            masks = s.select(old, [rows])
            self.assertEqual(masks["path"], [[0, 1, 2, 4]])
            self.assertEqual(masks["point"], [[1, 2, 3, 4]])
            self.assertEqual(masks, s.select(old, [rows]))
            self.assertRaises(ValueError, s.select, old, [rows[1:]])
            self.assertEqual(
                s.prediction([4], masks["path"][0], rows), [[0] * len(w), [9] * len(w)]
            )
            self.assertRaises(ValueError, s.prediction, [1], [0, 2, 3], rows)

    def test_padding_is_mandatory_and_contributes_to_score(self):
        rows = [[[0, 0, 0, -5, 5], [0, 0, 0, 0, 5]] for _ in s.weights()]
        with patch.object(s.b.cut, "COUNT", 5):
            masks = s.select([[]], [rows])
            self.assertEqual(masks["path"], [[0, 3, 4]])
            self.assertEqual(masks["point"], [[0, 1, 4]])
            for mask in masks.values():
                self.assertEqual(len(mask[0]), 3)
                self.assertEqual(mask[0][-1], 4)

    @skipIf(torch is None, "requires torch")
    def test_bottleneck_ties_and_rival(self):
        z = torch.tensor(
            [[4.0, 1.0, 0.0], [3.0, 3.0, 2.0], [3.0, 3.0, 2.0], [7.0, 0.0, 6.0]],
            requires_grad=True,
        )
        desc = (
            torch.tensor([0, 0, 0, 1]),
            torch.tensor([1, 2, 3, 4]),
            torch.tensor([0, 2, 2, 2]),
        )
        loss, col = s.bottleneck(z, ([0, 0], desc))
        self.assertEqual(float(loss.detach()), -2.0)
        self.assertEqual(col.tolist(), [2, 4])
        self.assertEqual(
            torch.autograd.grad(loss, z)[0].tolist(),
            [[0] * 3, [-1, 0, 1], [0] * 3, [-1, 0, 1]],
        )

    @skipIf(torch is None, "requires torch")
    def test_prefix_derivatives_match_finite_removal(self):
        # Each response sees all earlier positions of its own sequence.
        projection = torch.nn.Linear(4, 3, bias=False)
        with torch.no_grad():
            projection.weight.copy_(
                torch.tensor(
                    [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]
                )
            )
        body = SimpleNamespace(
            layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=projection))]
        )
        x = torch.arange(1, 25, dtype=torch.float32).view(2, 3, 4)
        batch = (x, (torch.arange(2), torch.tensor([2, 1]), torch.tensor([2, 2])))

        def forward(engine, batch):
            values, (r, c, _) = batch
            return projection(values.clone()).cumsum(1)[r, c]

        with (
            torch.no_grad(),
            patch.object(s.q.core, "backbone_of", return_value=body),
            patch.object(s.q, "forward", side_effect=forward),
            patch.object(s.b.cut, "BLOCK", 2),
            patch.object(s.h, "DEPTH", 1),
        ):
            before = forward(None, batch)
            _, [g] = s.slopes(None, batch)
            for j in range(2):
                for version in (0, 1):
                    cut = x.clone()
                    if version == 0:
                        cut[:, :, 2 * j : 2 * j + 2] = 0
                    else:
                        cut[batch[1][0], batch[1][1], 2 * j : 2 * j + 2] = 0
                    after = forward(None, (cut, batch[1]))
                    self.assertTrue(
                        torch.equal(g[:, version, j], (after - before)[:, 2])
                    )
            self.assertTrue(torch.equal(before, forward(None, batch)))
            self.assertFalse(projection._forward_pre_hooks)
            self.assertFalse(x.requires_grad)

    def test_schedule(self):
        import campaign
        import rule_anchor_trial as t
        import rule_product_alone as products
        import rule_transfer_work as work

        jobs = list(campaign.sequence_jobs())
        self.assertEqual(sum(job.marker == s.DONE for job in jobs), 1)
        self.assertIn(s.SOURCE.DONE, s.job().requires)
        for arm in s.ARMS:
            self.assertEqual(t.family(arm), (s, s.reset))
            self.assertIn(s.DONE, next(products.jobs([arm])).requires)
            self.assertEqual(work.files(arm), (s.model(arm), s.path(arm)))
            self.assertIn(work.marker(s.PARENT), work.job(arm).requires)
            for key in ("direct", "year", "fresh", "locked"):
                self.assertEqual(
                    sum(job.marker == t.marker(arm, key) for job in jobs), 1
                )
