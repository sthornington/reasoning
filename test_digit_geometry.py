"""Check sorted features and separation of centering and test data."""

import unittest

import digit_center as c
import digit_geometry as g


class TestRanking(unittest.TestCase):
    def test_recover_two_independent_labels_and_compare_magnitude(self):
        import torch

        x = torch.arange(10).repeat_interleave(10)
        y = torch.arange(10).repeat(10)
        feat = torch.stack([x, y, torch.full_like(x, 100)], 1).float()
        labels = torch.stack([x, y], 1)
        picks = g.order(feat, labels, 17, width=1)
        self.assertEqual(
            [picks[k].item() for k in ("answer", "operand", "energy")], [1, 0, 2]
        )
        self.assertRaises(ValueError, g.order, feat, labels, 17, width=4)
        self.assertRaises(ValueError, g.classes, torch.zeros_like(x))
        self.assertEqual(
            g.counts(g.classes(y).float(), y, g.classes(y).float(), y), [100, 50]
        )

    def test_source_only_centering(self):
        import torch

        x = torch.arange(4).float().repeat_interleave(100).view(400, 1)
        for j in range(4):
            before = c.shift(x, j)
            self.assertEqual(before.item(), (j ^ 3) - (j ^ 2))
            y = x.clone()
            y[(j // 2) * 200 : (j // 2 + 1) * 200] = 999
            torch.testing.assert_close(c.shift(y, j), before)
        self.assertRaises(ValueError, c.shift, x, 4)

    def test_synthetic_template_translation(self):
        import torch

        labels = torch.arange(10).repeat(40)
        x = torch.eye(10)[labels]
        x[100:200, 1] += 3
        x[300:, 1] += 3
        scores = c.evaluate(x, labels)
        for row in scores:
            self.assertEqual(row["center"], [100, 50])
        self.assertLess(scores[1]["cross"][0], 100)
