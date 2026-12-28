"""Exercise distinct-depth scans, transfer controls, weight fitting and rollback."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import order_checkpoint as c


class Checkpoint(unittest.TestCase):
    def test_depth_and_controls(self):
        for n in c.DEPTH.values():
            values = list(range(n))
            g = c.groups(values, n)
            self.assertEqual(g["strong"], values[-4:])
            self.assertEqual(g["quiet"], values[:4])
            self.assertEqual(g["mapped"], [round(i * (n - 1) / 25) for i in c.SOURCE])
            self.assertEqual(len({tuple(g[k]) for k in (*c.rep.RANDOM, "random")}), 9)
            self.assertRaises(ValueError, c.groups, values[:-1], n)
        self.assertEqual(c.groups(list(range(26)), 26)["mapped"], c.SOURCE)
        jobs = list(c.jobs())
        self.assertEqual(len(jobs), 3)
        self.assertEqual({j.marker for j in jobs}, {c.marker(r) for r in c.DEPTH})

    @torch.no_grad()
    def test_complete_weight_fit(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        cfg = Ministral3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=10,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            pad_token_id=0,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5531)
            engine = SimpleNamespace(model=Ministral3ForCausalLM(cfg).eval())
            batch = {
                k: (torch.randint(1, 128, (24, 9)), torch.full((24,), 8))
                for k in ["training", *(g + p for g in c.GROUPS for p in c.rep.PANELS)]
            }
        prompts = {k: ([], ["YES", "NO"] * 6) for k in batch}
        original = [v.clone() for v in engine.model.parameters()]
        with patch.object(c.h, "WEB", (7, 8)):
            result = c.experiment(engine, 10, batch, prompts, {"YES": {2}, "NO": {3}})
        for a, b in zip(engine.model.parameters(), original, strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertFalse(
            any(
                m._forward_hooks or m._forward_pre_hooks for m in engine.model.modules()
            )
        )
        self.assertNotEqual(result["scores"]["full"], result["scores"]["base"])
        c.validate({"depth": 10}, result)
        del result["scores"]["reverse"]
        self.assertRaises(ValueError, c.validate, {"depth": 10}, result)
