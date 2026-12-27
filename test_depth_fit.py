"""Guard the shared-teacher comparison and the actual reuse of trainable projections."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

import depth_fit as study
import transfer
from depth_report import paired, stop_summary
from host_snapshot import fingerprint
from inquiry import write
from relay_study import panel
from skills_probe import digest


class FitChecks(unittest.TestCase):
    def test_identical_examples_include_wrong_letters(self):
        a = [{"uid": q.uid, "answer": "A", "done": True} for q in panel(study.FIT)]
        b = [dict(r, answer="B") for r in a]
        a[0].update(done=False, answer="")
        b[1]["answer"] = "two"
        labels = study.matched(a, b)
        self.assertTrue(all(len(rows) == 286 for rows in labels.values()))
        for arm, letter in [("quick", "A"), ("mapped", "B")]:
            self.assertTrue(all(r["gold"] == letter for r in labels[arm]))
            self.assertEqual(
                [r["user"] for r in labels[arm]], [r["user"] for r in labels["key"]]
            )
        with self.assertRaises(ValueError):
            study.matched(a[::-1], b)

    def test_queue_requires_teacher_outputs_and_reload(self):
        from campaign import plan

        jobs = {j.key: j for j in plan()}
        for seed in study.SEEDS:
            base = jobs["check-steps-" + study.source(seed)]
            self.assertIn(jobs[f"depth-visits-{seed}"].marker, base.requires)
            for name in study.candidates(seed):
                train = jobs["fit-steps-" + name]
                reload = jobs["check-steps-" + name]
                self.assertIn(base.marker, train.requires)
                for mode in ("direct", "deliberating"):
                    self.assertIn(
                        study.path("teacher", study.FIT, mode), train.requires
                    )
                self.assertIn(train.marker, reload.requires)
                for prefix in ("mcp-", "reasoning-guard-"):
                    self.assertIn(reload.marker, jobs[prefix + name].requires)

    def test_stopping_across_identical_starts(self):
        targets = panel(study.FINAL)
        rows = [{"uid": q.uid, "answer": q.gold, "done": True} for q in targets]
        self.assertEqual(stop_summary(rows), (288, 72, 72, 72, 0, 0, 0, 72, 72))
        sixth = {}
        for q in targets:
            i, step, j = map(int, q.uid.split("-")[-3:])
            if step == 6:
                sixth[i, j] = q.gold
        for r in rows:
            i, step, j = map(int, r["uid"].split("-")[-3:])
            if step == 5:
                r["answer"] = sixth[i, j]
        self.assertEqual(stop_summary(rows), (216, 72, 0, 0, 72, 72, 72, 72, 0))
        for r in rows:
            i, step, j = map(int, r["uid"].split("-")[-3:])
            if step == 5:
                r["answer"] = sixth[i, (j + 1) % 3] if i else ""
                r["done"] = bool(i)
        self.assertEqual(stop_summary(rows), (216, 72, 0, 0, 69, 0, 0, 72, 0))
        with self.assertRaises(ValueError):
            stop_summary(rows[::-1])
        with self.assertRaises(ValueError):
            stop_summary(rows[1:])

    def test_pairing(self):
        self.assertEqual(paired({1, 2, 4}, {1, 2, 5, 6})[:3], (2, 1, "+4.17"))
        with self.assertRaises(ValueError):
            paired({24}, set())

    @unittest.skipUnless(
        importlib.util.find_spec("transformers")
        and importlib.util.find_spec("transformers.models.ministral3"),
        "Requires Ministral3",
    )
    def test_tied_training_merges_and_rolls_back(self):
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3Config,
            Ministral3ForCausalLM,
        )

        cfg = Ministral3Config(
            vocab_size=64,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_hidden_layers=10,
            intermediate_size=64,
            max_position_embeddings=262144,
            tie_word_embeddings=True,
            pad_token_id=0,
        )
        torch.manual_seed(10)
        engine = SimpleNamespace(
            model=Ministral3ForCausalLM(cfg).eval(), tok=SimpleNamespace(pad_token_id=0)
        )
        fp = fingerprint(engine.model)
        x = torch.randint(1, 63, (3, 11))
        y = torch.tensor([2, 3, 4])
        rows = [{"gold": str(i)} for i in range(3)]
        info = {"source": fp, "labels": digest(rows), "start": 4, "mode": "repeat"}
        original_batch = transfer.batch

        def host_batch(examples, pad, device):
            return original_batch(examples, pad, "cpu")

        def store(e, folder):
            self.assertEqual(len(e.model.model.layers), 10)
            self.assertNotEqual(fp, fingerprint(e.model))
            write(
                folder / "export.json",
                {"parameters": 128, "bytes": 512, "digest": fingerprint(e.model)},
            )

        seed = study.SEEDS[0]
        with (
            TemporaryDirectory() as tmp,
            patch.object(study, "LAB", Path(tmp)),
            patch.object(study, "batches", side_effect=lambda *_: iter([(x, y)])),
            patch.object(study, "params", return_value=info),
            patch.object(study, "supervision", return_value={"mapped": rows}),
            patch.object(study, "load_checked", return_value=(engine, fp)),
            patch.object(study, "store", side_effect=store),
            patch.object(transfer, "batch", side_effect=host_batch),
            patch.object(
                transfer,
                "encode",
                side_effect=lambda t, r: ([1, 2, 3, 4], [int(r["gold"]) + 5, 10]),
            ),
        ):
            write(
                Path(tmp) / study.source(seed) / "export.json",
                {"parameters": 128, "bytes": 512, "digest": fp},
            )
            write(Path(tmp) / study.source(seed) / "width.json", {"width": 12})
            study.train(seed, "shared")
            self.assertEqual(fingerprint(engine.model), fp)
            self.assertEqual(len(engine.model.model.layers), 10)
            self.assertTrue(
                (Path(tmp) / study.model(seed, "shared") / "depth_fit.json").exists()
            )
