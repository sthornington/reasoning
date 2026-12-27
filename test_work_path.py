"""Test suffix-only donor swaps on the same transformer modules used on the GB10."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import work_path as w
from live_reserve import fresh
from reasoning_guard import questions


class WorkPath(unittest.TestCase):
    def test_disjoint_pairs(self):
        rows = [q for seed in w.SEEDS for q in w.tasks(seed)]
        self.assertEqual(
            len(
                {q.prompt for q in rows}
                - {q.prompt for q in fresh() + questions() + w.d.examples()}
            ),
            96,
        )
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(a.uid[:-1], b.uid[:-1])
            self.assertEqual(a.answer[:-1], b.answer[:-1])
            self.assertNotEqual(a.answer[-1], b.answer[-1])
        self.assertFalse(w.contains("152, -52, 523, 52", "52"))
        self.assertTrue(w.contains("value = 52.", "52"))

    @torch.inference_mode()
    def test_reversals_leave_both_controls_unchanged(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        cfg = Ministral3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            pad_token_id=0,
        )
        engine = SimpleNamespace(model=Ministral3ForCausalLM(cfg).eval())
        rows = [
            ("balance", True, [[1, v, 7, 8, 9] for v in [5, 6, 12]], 3, 5, 6),
            ("balance", False, [[2, 3, v, 11, 14] for v in [6, 5, 17]], 2, 6, 5),
        ]
        batch = next(w.batches(rows, 0, device="cpu"))
        self.assertEqual(
            batch["coordinates"].T.tolist(), [[0, 2], [0, 3], [0, 4], [3, 3], [3, 4]]
        )
        with patch.object(w, "SITES", {"one": ([0], "attention"), "two": ([1], "mlp")}):
            before = w.margins(engine, batch)
            results = w.measure(engine, [[batch]])
            self.assertEqual(len(results[0][0]), 5)
            self.assertTrue(torch.equal(before, w.margins(engine, batch)))
            self.assertGreater(max(abs(v[3]) for v in results[0]), 0)
            with (
                self.assertRaisesRegex(RuntimeError, "abort"),
                w.exchange(engine, batch, "one"),
            ):
                raise RuntimeError("abort")
            self.assertTrue(torch.equal(before, w.margins(engine, batch)))

    def test_selection_uses_first_seed_and_excludes_joint_substitutions(self):
        from work_path_report import tables

        def data(k):
            return [
                [1.0, -1.0, 0.0, k, 3.0, 1.0, 2.0, 0.0, 0.0, 10.0, 11.0]
                for _ in range(4)
            ]

        record = {
            "panels": [[["grid", True], ["grid", False]] * 2] * 2,
            "effects": {"parent": [data(1.0), data(12.0)]},
        }
        chosen, rows, components = tables(record)
        self.assertEqual(chosen, "early mlp")
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(components), 2)
        self.assertIn("+3.00 to +3.00", components[1])
        self.assertIn("| 4 | 4 | 4 | 0 |", rows[0])
