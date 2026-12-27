import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

import route_restore as r


class Restoration(unittest.TestCase):
    def test_frozen_choice_with_separate_losses(self):
        scores = {s: [[float(s[1:][0]), 1, 0, 0]] * 12 for s in r.SITES}
        scores["q9"] = [[10, 2, 0, -8]] * 12
        scores["v9"] = [[10, 2, -9, 0]] * 12
        out = r.selection(scores)
        self.assertEqual(out["high"], ["q8", "v8"])
        self.assertEqual(out["low"], ["q9", "v9"])
        self.assertEqual(len({s for pair in out.values() for s in pair}), 6)
        self.assertEqual(out, r.selection(scores))
        for bad in ([[0, 0, 0, 0]] * 16, [[1, 2, float("nan"), 1]] * 12):
            with self.assertRaises(ValueError):
                r.selection(dict(scores, q9=bad))
        with self.assertRaises(ValueError):
            r.batches(None, "test", "cpu")

    def test_all_tokens_and_termination(self):
        tok = SimpleNamespace(pad_token_id=0, eos_token_id=2)
        with patch.object(r, "encode", return_value=([1, 3], [3, 4, 2])):
            data = r.batches(tok, "replicate", device="cpu")
        self.assertEqual([len(v) for v in data], [8, 8])
        model = SimpleNamespace(
            model=lambda input_ids, use_cache: SimpleNamespace(
                last_hidden_state=torch.zeros(*input_ids.shape, 8)
            ),
            lm_head=torch.nn.Identity(),
        )
        measured = r.measure(SimpleNamespace(model=model), data)
        self.assertEqual(tuple(measured.shape), (16, 4))
        torch.testing.assert_close(
            measured, torch.full_like(measured, -3 * torch.log(torch.tensor(8.0)))
        )

    def test_queue_uses_saved_replayed_students(self):
        import campaign
        import policy_public as public
        import reasoning_guard as reasoning

        jobs = {job.key: job for job in campaign.plan()}
        for key in r.ARMS:
            name = r.name(key)
            self.assertIn(name, public.models(r.SEED))
            self.assertIn(name, reasoning.models(r.SEED))
            self.assertIn(r.SCAN, jobs["restore-test-" + key].requires)
            for prefix in ("mcp-", "reasoning-guard-"):
                self.assertIn(r.complete(key), jobs[prefix + name].requires)

    def test_report_pairs_actual_successes_and_checks_model(self):
        import route_restore_report as report

        questions = r.panel(r.FINAL)
        commands = r.commands.examples("test")

        def example(k):
            rows = [
                {"uid": q.uid, "done": True, "answer": q.gold if i != k else ""}
                for i, q in enumerate(questions)
            ]
            station = {
                "model": "known",
                "protocol": r.commands.protocol("test"),
                "rows": [
                    {"uid": q.uid, "done": True, "text": q.gold if i != k else ""}
                    for i, q in enumerate(commands)
                ],
            }
            return "public", "known", station, rows, None

        with (
            patch.object(r, "SCAN") as scan,
            patch.object(r, "complete") as completed,
            patch.object(r, "validate", return_value=({}, {})),
            patch.object(report, "likelihood_tables", return_value=[]),
            patch.object(report, "file_audit", return_value=[]),
            patch.object(report, "mcp", return_value=None),
            patch.object(report, "baseline", return_value=example(0)),
            patch.object(report, "verified", return_value=example(9)) as checked,
        ):
            scan.is_file.return_value = True
            completed.return_value.is_file.return_value = True
            lines = report.results()
            self.assertIn(
                "| Highest score | 287 | – | – | 48 | 47 | 48 | 47 | – |", lines
            )
            self.assertIn(
                "| Highest score | Starting student | 1 / 1 | – | – | 1 / 0 | 0 / 1 | 0 / 0 | 1 / 1 | – |",
                lines,
            )
            checked.return_value[2]["model"] = "substitution"
            with self.assertRaises(ValueError):
                report.results()

    def test_file_audit_detects_an_extra_change(self):
        from route_restore_audit import compare

        class Tensors(dict):
            get_tensor = dict.__getitem__

        original = Tensors(
            {
                f"model.layers.{s[1:]}.self_attn.{s[0]}_proj.weight": torch.zeros(
                    3, 2, dtype=torch.bfloat16
                )
                for s in r.SITES
            }
        )
        fit = Tensors({k: x + 1 for k, x in original.items()})
        chosen = {"mock": ["q4", "v5"]}
        child = Tensors(fit)
        for key in (
            "model.layers.4.self_attn.q_proj.weight",
            "model.layers.5.self_attn.v_proj.weight",
        ):
            child[key] = original[key]
        output = compare((original, fit), {"mock": child}, chosen)
        self.assertEqual(output["v5"][:2], (6, 6))
        child["model.layers.4.self_attn.q_proj.weight"] = torch.ones(
            3, 2, dtype=torch.bfloat16
        )
        with self.assertRaises(ValueError):
            compare((original, fit), {"mock": child}, chosen)

    def test_full_scan_and_saved_weight_reproduction(self):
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
        torch.manual_seed(330)
        tok = SimpleNamespace(save_pretrained=lambda path: None)
        orig = SimpleNamespace(model=Ministral3ForCausalLM(cfg).eval(), tok=tok)
        engine = copy.deepcopy(orig)
        for proj in r.modules(r.projections(engine), r.SITES):
            with torch.no_grad():
                proj.weight.add_(0.01 * torch.randn_like(proj.weight))
        a, b = r.fingerprint(orig.model), r.fingerprint(engine.model)
        data = {
            k: [
                [
                    r.batch(
                        [([1, 3, i % 10 + 4], [7, 8, 2]) for i in range(width * n)],
                        0,
                        "cpu",
                    )
                ]
                for width in (8, 12)
            ]
            for k, n in r.COUNT.items()
        }
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ref = folder / r.label(r.SEED, r.FIT)
            ref.mkdir()
            r.store(engine, ref)
            r.write(ref / "width.json", {})
            with (
                patch.multiple(
                    r,
                    LAB=folder,
                    BASE=folder,
                    SELECTION=folder / "pick.json",
                    SCAN=folder / "scan.json",
                ),
                patch.object(
                    r, "metadata", return_value={"sources": {"base": a, r.FIT: b}}
                ),
                patch.object(r, "batches", side_effect=lambda t, k: data[k]),
                patch.object(r.commands, "evaluate"),
                patch.object(r, "load_checked", side_effect=[(orig, a), (engine, b)]),
            ):
                r.scan()
                self.assertEqual(
                    [r.fingerprint(x.model) for x in (orig, engine)], [a, b]
                )
                selection, rep = r.validate()
                from route_restore_report import likelihood_tables

                table = likelihood_tables(selection, rep)
                self.assertEqual(
                    len([s for s in table if s.startswith(("| q", "| v"))]), 12
                )
                path = folder / r.name("high")
                restored = SimpleNamespace(
                    model=Ministral3ForCausalLM.from_pretrained(path / "model").eval()
                )
                self.assertEqual(r.fingerprint(restored.model), rep["exports"]["high"])
                with torch.inference_mode():
                    self.assertEqual(
                        r.measure(restored, data["replicate"]).tolist(),
                        r.read(path / "restore.json")["replay"],
                    )
                rep["joint"]["high"][0][0] += 0.1
                r.write(r.SCAN, rep)
                with self.assertRaises(ValueError):
                    r.validate()
