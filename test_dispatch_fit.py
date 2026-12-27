"""Controls for locating evidence-sensitive heads and editing only their columns."""

import unittest

from dispatch_fit import adapter
from dispatch_probe import DEPTH, HEADS, by_layer, changes, contrasts, select
from dispatch_study import ACTIONS, examples
from policy_train import targets


class DispatchFitTests(unittest.TestCase):
    def test_contrast_cancels_constant_action_bias(self):
        import torch

        z = torch.zeros(2, 4, 4)
        z[:, 0, 0] = 2
        z[:, 1, 1] = 3
        for scores in (z, z + torch.tensor([-8, 10, 0, 0])):
            torch.testing.assert_close(
                contrasts(scores.flatten(0, 1)), torch.tensor([[2.0, 3.0]])
            )
        with self.assertRaises(ValueError):
            contrasts(z[0])

    def test_matched_controls(self):
        import torch

        x = torch.arange(HEADS * DEPTH).float().reshape(1, DEPTH, HEADS)
        sites = select(x)
        self.assertEqual(sites, select(x))
        chosen = by_layer(sites["selected"])
        for arm in ("weak", "random"):
            control = by_layer(sites[arm])
            self.assertEqual(chosen.keys(), control.keys())
            for layer in chosen:
                self.assertFalse(set(chosen[layer]) & set(control[layer]))
        scale = changes(sites["selected"], "cpu")
        self.assertEqual((scale != 1).sum().item(), 32)
        torch.testing.assert_close(
            scale + changes(sites["reverse"], "cpu"), torch.full_like(scale, 2)
        )

    def test_merged_head_columns(self):
        import torch

        proj = torch.nn.Linear(12, 5, bias=False)
        before = proj.weight.detach().clone()
        x = torch.randn(2, 4, 12)
        (_, b), merge, _ = adapter(proj, [0, 2], 2, span=3)
        with torch.no_grad():
            b.normal_()
            target = proj(x)
            merge()
            torch.testing.assert_close(proj(x), target)
            same = torch.eq(proj.weight, before).all(0)
            self.assertEqual(
                same.tolist(), [False] * 3 + [True] * 3 + [False] * 3 + [True] * 3
            )

    def test_shuffle_by_dispatch_action(self):
        import torch

        data = examples("fit")[:32]
        record = {
            "rows": [
                {"uid": q.uid, "scores": [-i / 10, 0, -1, -2]}
                for i, q in enumerate(data)
            ]
        }
        labels, q = targets(
            data, record, "soft", "cpu", initials=tuple(a[0] for a in ACTIONS)
        )
        other, shuffled = targets(
            data, record, "shuffled", "cpu", initials=tuple(a[0] for a in ACTIONS)
        )
        self.assertTrue(torch.equal(labels, other))
        self.assertTrue((q[:, 0] != shuffled[:, 0]).all())
        for action in range(4):
            torch.testing.assert_close(
                q[labels == action].sum(0), shuffled[labels == action].sum(0)
            )
