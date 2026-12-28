"""Offline checks for command recovery at a fixed deployment size."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

import action_recovery as ar
import gate_prefix


class Recovery(unittest.TestCase):
    def test_reading_and_search_denominators(self):
        rows = [
            {
                "uid": q["uid"],
                "actions": [["web" if q["need"] != "read" else "cutoff", "", 0]],
            }
            for q in ar.g.panel()
        ]
        self.assertEqual(ar.first_actions(rows), [120, 0, 0, 0, 0, 24])
        rows[0]["uid"] = "wrong"
        self.assertRaises(ValueError, ar.first_actions, rows)

    def test_controls_keep_command_and_close(self):
        samples = [([1, 34], [8, 9], [5, 11, 2])] * ar.EXAMPLES
        for mode, work in (
            ("work", [8, 9]),
            ("empty", []),
            ("reverse", [9, 8]),
            ("random", [8, 9]),
        ):
            batch = ar.examples(samples, mode)
            self.assertEqual(len(batch), ar.p.STEPS)
            self.assertTrue(
                all(xs == [([1, 34, *work, 35], [5, 11, 2])] * 8 for xs in batch)
            )
        self.assertRaises(ValueError, ar.examples, samples, "unknown")
        seqs = [[[8, 9], 2, "closed"]] * ar.EXAMPLES
        self.assertEqual(ar.r.stats(seqs, ar.EXAMPLES)["kept"], 384)
        self.assertRaises(ValueError, ar.r.check_work, seqs[:-1], ar.EXAMPLES)

    def test_schedule(self):
        import campaign

        plan = list(campaign.plan())
        jobs = {job.key: i for i, job in enumerate(plan)}
        for kind in ar.f.MODELS:
            fit = ar.job(kind)
            self.assertLess(jobs[ar.r.job(kind).key], jobs[fit.key])
            self.assertEqual(len(ar.arms(kind)), 4)
            for key in ar.arms(kind):
                self.assertEqual(ar.f.receipt(key), fit.marker)
                for stage in (
                    "state-tool-direct-",
                    "independent-direct-",
                    "independent-deliberating-",
                    "layer-reserve-",
                ):
                    self.assertLess(jobs[fit.key], jobs[stage + key])

    def test_lookup_subsets(self):
        panel = gate_prefix.g.panel()
        data = {"lengths": [17 if q["need"] == "web" else 16 for q in panel]}
        scores = {
            stage: ({q["uid"] for q in panel if q["need"] != "web"},)
            for stage in ("empty", "first4", "first16", "full", "reverse")
        }
        rows = gate_prefix.subsets(data, scores)
        self.assertEqual(
            [v[1:] for v in rows], [[72] * 6, [48] + [0] * 5, [48] + [0] * 5]
        )

    @torch.no_grad()
    def test_four_fits_reload_and_rollback(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        model_cfg = Ministral3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=48,
            num_hidden_layers=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
        )
        with torch.random.fork_rng(devices=[]), TemporaryDirectory() as tmp:
            torch.manual_seed(234)
            model = Ministral3ForCausalLM(model_cfg).eval().requires_grad_(False)
            engine = SimpleNamespace(model=model, tok=SimpleNamespace(pad_token_id=0))
            parent = [
                (torch.randn(8, 48).half() / 30, torch.randn(16, 8).half() / 30)
                for _ in range(8)
            ]
            source = ar.a.source("cut")
            cfg = {
                "width": 48,
                "adapter": "test",
                "source": source,
                "seed": 42,
                "steps": 2,
                "layers": {"best": [4, 5, 6, 7], "random": [0, 1, 2, 3]},
            }
            training = [([1, i + 3, 34], [9, 12, 13], [7, 8, 2]) for i in range(16)]

            def path(key):
                return Path(tmp) / (key + ".pt")

            def save(gg, dest, params):
                with dest.open("wb") as stream:
                    torch.save(params, stream)
                return torch.load(dest, weights_only=True)

            batch = ar.s.n.transfer.batch
            save(None, path(source), parent)
            with (
                patch.object(ar.f, "path", path),
                patch.object(ar.f.r.b, "load_adapter", lambda *args: parent),
                patch.object(ar.d, "export", save),
                patch.object(
                    ar.s.n.transfer, "batch", lambda xs, pad, dev: batch(xs, pad, "cpu")
                ),
                patch.object(ar.p, "guards", lambda: None),
                patch.object(
                    ar.p, "encode", lambda *_: [[1, i, 12] for i in range(3, 11)]
                ),
                patch.object(ar.p, "STEPS", 2),
            ):
                edits = ar.train(engine, None, cfg, training)
                data = {
                    "work_digest": "2" * 64,
                    "work": {"closed": 192, "early": 0, "kept": 384, "capped": 0},
                    "edits": edits,
                }
                ar.validate(cfg, data)
                edits[ar.arms("cut")[0]]["layers"] = [2, 3, 4, 5]
                self.assertRaises(ValueError, ar.validate, cfg, data)
            self.assertFalse(
                any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
            )
