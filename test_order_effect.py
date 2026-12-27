import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import order_effect as o


class Placement(unittest.TestCase):
    def test_only_selection_outcomes_and_signed_differences(self):
        previous = list(range(19))
        ref = {
            "select": {"web": 1.0, "rule": -1.0},
            "replicate": {"web": 1.0, "rule": -1.0},
        }
        rows = []
        for i in range(o.N):
            diff = -i if i in previous else i
            rows.append(
                {
                    "select": {"rule": diff - 1, "web": 1},
                    "replicate": {"rule": -diff - 1, "web": 1},
                }
            )
        choices = o.plans(previous, ref, rows)
        self.assertEqual(choices["place-fit"], list(range(7, 26)))
        self.assertEqual(choices["place-low"], previous)
        self.assertEqual(len(set(choices["place-random"])), 19)
        predicted = o.predicted(previous, choices["place-fit"], ref, rows)
        self.assertEqual(predicted["select"]["rule"], 133.0)
        self.assertEqual(predicted["replicate"]["rule"], -133.0)
        for row in rows:
            del row["replicate"]
        self.assertEqual(o.plans(previous, ref, rows), choices)
        self.assertRaises(ValueError, o.plans, [1] * 19, ref, rows)

    def test_transplant_uses_current_input(self):
        module = torch.nn.Linear(3, 3)
        module.act_fn = F.silu
        gate, up, down = torch.randn(2, 3), torch.randn(2, 3), torch.randn(3, 2)
        engine = SimpleNamespace(
            model=SimpleNamespace(
                model=SimpleNamespace(layers=[SimpleNamespace(mlp=module)])
            )
        )
        x = torch.randn(4, 3)
        old = module(x)
        with o.substitute(engine, [(gate, up, down)], [0]):
            for z in (x, -x):
                expected = F.linear(F.silu(F.linear(z, gate)) * F.linear(z, up), down)
                self.assertTrue(torch.equal(module(z), expected))
        self.assertTrue(torch.equal(old, module(x)))
        with (
            self.assertRaises(IndexError),
            o.substitute(engine, [(gate, up, down)], [0, 1]),
        ):
            self.fail()
        self.assertFalse(module._forward_hooks)

    def test_queue(self):
        jobs = list(o.jobs())
        self.assertEqual(len({j.key for j in jobs}), 7)
        self.assertRaises(ValueError, o.path, o.SOURCE)
