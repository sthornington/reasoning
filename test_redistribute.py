"""Verify exact storage budget and independent mixed-width reload."""

import importlib.util
import tempfile
import unittest
from collections import Counter

import torch

from ask_core import causal_model
from host_snapshot import fingerprint
from redistribute import BUDGET, EXTRA, GROUPS, LARGER, larger_profiles, profiles
from subtraction import choose


class RedistributionTests(unittest.TestCase):
    def test_larger_budget(self):
        choice = choose(range(26))
        plans = larger_profiles(choice)
        self.assertEqual(set(plans), set(LARGER))
        for arm, sizes in plans.items():
            self.assertEqual(sum(sizes), 26 * BUDGET + EXTRA)
            if arm == "uniform":
                self.assertEqual(Counter(sizes), {5856: 18, 5888: 8})
            else:
                self.assertEqual(Counter(sizes), {8352: 6, 5120: 20})
        self.assertEqual(
            [i for i, n in enumerate(plans["retained"]) if n == 8352],
            sorted(choice["top"]),
        )

    def test_constant_budget(self):
        selection = choose([float((i * 17) % 26) for i in range(26)])
        result = profiles(selection)
        self.assertEqual(set(result), set(GROUPS))
        shortened = [i for i, w in enumerate(result["top"]) if w == 4096]
        for key, widths in result.items():
            self.assertEqual(sum(widths), BUDGET * 26)
            self.assertEqual(Counter(widths), {8352: 6, 4160: 17, 4096: 3})
            self.assertEqual([i for i, w in enumerate(widths) if w == 4096], shortened)
            wide = {i for i, w in enumerate(widths) if w == 8352}
            self.assertEqual(wide, set(selection.get(key, range(20, 26))))
        selection["top"][0] = 26
        with self.assertRaises(ValueError):
            profiles(selection)

    @unittest.skipUnless(
        importlib.util.find_spec("transformers.models.ministral3")
        if importlib.util.find_spec("transformers")
        else None,
        "requires Ministral3",
    )
    def test_roundtrip(self):
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3Config,
            Ministral3ForCausalLM,
        )

        from core_fit import assign

        cfg = Ministral3Config(
            vocab_size=128,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_hidden_layers=3,
            intermediate_size=64,
            max_position_embeddings=262144,
            tie_word_embeddings=True,
            pad_token_id=0,
        )
        torch.manual_seed(42)
        original = Ministral3ForCausalLM(cfg).eval()
        cfg.ffn_widths = [48, 32, 64]
        cfg.intermediate_size = 48
        for layer, w in zip(original.model.layers, cfg.ffn_widths, strict=True):
            mlp = layer.mlp
            assign(
                layer,
                (
                    mlp.gate_proj.weight[:w].clone(),
                    mlp.up_proj.weight[:w].clone(),
                    mlp.down_proj.weight[:, :w].contiguous(),
                ),
            )
        ids = torch.arange(1, 7).unsqueeze(0)
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            expected = original(ids).logits
            original.save_pretrained(tmp)
            restored = (
                causal_model(tmp)
                .from_pretrained(tmp, local_files_only=True, attn_implementation="sdpa")
                .eval()
            )
            self.assertEqual(fingerprint(original), fingerprint(restored))
            torch.testing.assert_close(restored(ids).logits, expected)
            self.assertIs(restored.lm_head.weight, restored.model.embed_tokens.weight)
