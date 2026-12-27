import unittest
from types import SimpleNamespace
from unittest.mock import patch

import bit_calibrate as b
import bit_map as m
import bit_patch as p
import bit_tensors as t
from relay_study import panel


class SelectionTests(unittest.TestCase):
    def test_inventory_and_storage(self):
        names = t.native_names()
        self.assertEqual(len(set(names.values())), 236)
        self.assertTrue(b.inventory().keys() <= names.keys())
        self.assertEqual(
            names["blk.12.ffn_down.weight"], "model.layers.12.mlp.down_proj.weight"
        )
        low = 1228004352
        self.assertLessEqual(low + 4 * p.UPGRADE, b.BUDGET)
        self.assertGreater(low + 5 * p.UPGRADE, b.BUDGET)

    def test_teacher_and_families(self):
        rows = [{"done": True, "answer": q.gold} for q in panel(m.FIT)]
        with (
            patch("bit_map.read", return_value={}),
            patch("bit_map.rs.check", return_value=rows),
        ):
            groups = m.panels()
            a, r = groups.values()
            self.assertEqual((len(a), len(r)), (36, 180))
            self.assertFalse({q.prefix for q in a} & {q.prefix for q in r})
            self.assertEqual(len({q.prefix for q in r}), 20)
            rows[12]["done"] = False
            with self.assertRaises(ValueError):
                m.panels()

    def test_rank_by_signed_improvement_or_smallest_magnitude(self):
        shifts = list(range(-13, 13))
        selected = m.selections(shifts)
        self.assertEqual(selected["mapped"], [25, 24, 23, 22])
        self.assertEqual(selected["weak"], [13, 12, 14, 11])
        self.assertEqual(
            selected["random"], m.selections([-x for x in shifts])["random"]
        )
        for bad in (shifts[1:], shifts[:25] + [float("nan")]):
            with self.assertRaises(ValueError):
                m.selections(bad)

    def test_margin_cancels_common_preferences(self):
        import torch

        labels = torch.tensor([2, 0, 1])
        scores = torch.tensor(
            [[0.0, 1.0, 3.0, 5.0], [3.0, 0.0, 1.0, 0.0], [1.0, 3.0, 0.0, 0.0]]
        )
        x = m.margins(scores, labels)
        self.assertEqual(x.shape, (1, 3))
        self.assertEqual(float(x[0, 2]), 2)
        self.assertAlmostEqual(float(x[0, 0]), 2.5)
        y = m.margins(scores + torch.tensor([1.0, 2.0, 3.0, 4.0]), labels)
        self.assertAlmostEqual(float(x[0, 0]), float(y[0, 0]), places=5)
        self.assertNotEqual(float(x[0, 1]), float(y[0, 1]))

    def test_restore_attention_layout(self):
        import torch

        for kind, n in [("q", 32), ("k", 8)]:
            x = torch.arange(n * 128 * 4).reshape(-1, 4)
            y = x.reshape(n, 2, 64, 4).transpose(1, 2).reshape_as(x)
            self.assertTrue(torch.equal(x, t.restore(y, f"blk.2.attn_{kind}.weight")))

    def test_rollbacks_on_exception_and_equivalent_hooks(self):
        import torch

        proj = torch.nn.Linear(5, 2, bias=False)
        layer = SimpleNamespace(mlp=SimpleNamespace(down_proj=proj))
        x = torch.ones(3, 5)
        old = proj(x).detach()
        high = torch.ones_like(proj.weight)
        with torch.no_grad(), patch("bit_map.layers_of", return_value=[layer]):
            for actual in (True, False):
                with (
                    self.assertRaises(RuntimeError),
                    m.replace(None, [high], [0], actual=actual),
                ):
                    self.assertTrue(torch.equal(proj(x), x @ high.T))
                    raise RuntimeError
                self.assertTrue(torch.equal(old, proj(x)))
                self.assertFalse(proj._forward_hooks)
