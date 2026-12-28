"""Budget, held-out assignment, probe reconstruction and weight restoration."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import width_transfer as w


class Transfer(unittest.TestCase):
    def test_donors(self):
        profiles = {"a": [0, 1, 3, 2], "b": [0, 2, 0, 2], "c": [0, 3, 1, 2, 1, 2]}
        first = w.allocations("a", profiles, 64)
        profiles["a"] = [-x for x in [0, 1, 3, 2]]
        second = w.allocations("a", profiles, 64)
        self.assertNotEqual(first["own"], second["own"])
        self.assertEqual(first["others"], second["others"])
        self.assertEqual(w.resample([0, 1], 4), [0, 0.25, 0.75, 1])
        for key, v in first.items():
            self.assertEqual(sum(v), 192)
            for a, b in zip(v[::2], v[1::2], strict=True):
                self.assertEqual(
                    sorted([a, b]), [48, 48] if key == "uniform" else [40, 56]
                )
        self.assertEqual(first["reverse"], [first["others"][i ^ 1] for i in range(4)])

    def test_reconstruction(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        tr = w.tr
        cfg = Ministral3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
        )
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(482)
            engine = SimpleNamespace(model=Ministral3ForCausalLM(cfg).eval())
            orig = {k: v.clone() for k, v in engine.model.state_dict().items()}
            data = {
                key: tr.p.batch(
                    [
                        ([1, i % 31 + 3, 34], [j + 10, 11 + i % 31], [i % 17 + 9, 2])
                        for i in range(n)
                    ],
                    0,
                    "cpu",
                )
                for j, (key, n) in enumerate(
                    (("fit", 128), ("checked", 64), ("direct", 128))
                )
            }
            base = {"layers": 4, "hidden": 16, "width": 64, "keep": 48}
            _, indices = tr.calibrate(engine, data["fit"], base)
            source = {"original": tr.count(engine)}
            intact = tr.probe(engine, data)
            with tr.sliced(tr.core.layers_of(engine), indices["cut"], base):
                source["narrowed"] = tr.count(engine)
                cut = tr.probe(engine, data)
                source["scores"] = {"cut": tr.p.compare(cut, intact, cut)}
            cfg = {
                "role": "student",
                "base": base,
                "parameters": source["narrowed"],
                "schedules": w.allocations(
                    "a", {"a": [1, 2, 2, 1], "b": [1, 2, 1, 2], "c": [2, 1, 1, 2]}, 64
                ),
            }
            panels = {k: data["direct"] for k in w.PANELS}
            with (
                patch.object(tr, "checked", return_value=source),
                patch.object(tr, "batches", return_value=data),
            ):
                rows = w.trial(engine, cfg, panels)
            doc = {"config": cfg, "data": rows, "digest": w.digest(rows)}
            w.verify(doc, cfg)
            self.assertTrue(
                all(
                    torch.equal(v, orig[k])
                    for k, v in engine.model.state_dict().items()
                )
            )
            rows["uniform"][0]["target"][0] += 1
            doc["digest"] = w.digest(rows)
            self.assertRaises(ValueError, w.verify, doc, cfg)
