"""Exercise sequential corrections, projection rollback and answer scoring on CPU."""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import drift_fit as d
from reasoning_guard import questions


class Feed(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = nn.Linear(5, 7, bias=False)
        self.gate_proj = nn.Linear(5, 7, bias=False)
        self.down_proj = nn.Linear(7, 5, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = Feed()


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 5)
        self.layers = nn.ModuleList([Block(), Block(), Block()])

    def forward(self, input_ids, use_cache):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = h + layer.mlp(h)
        return SimpleNamespace(last_hidden_state=h)


class DriftTests(unittest.TestCase):
    def test_regression_and_weights(self):
        x = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 2.0], [2.0, 4.0, 9.0]])
        y = torch.tensor([[1.0, -1.0], [1.0, 1.0], [0.0, -2.0]])
        weights = torch.tensor([1.0, 0.5, 0.5])
        got = d.solve(x, y, weights)
        xx = x.T @ (x * weights[:, None])
        lhs = xx + d.RIDGE * xx.diag().diag()
        self.assertTrue(
            torch.allclose(lhs @ got.T, x.T @ (y * weights[:, None]), atol=1e-5)
        )
        with self.assertRaises(ValueError):
            d.solve(x, y, torch.zeros(3))

    @torch.inference_mode()
    def test_propagation_and_rollback(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8271)
            teacher = SimpleNamespace(model=SimpleNamespace(model=Tiny()))
            student = copy.deepcopy(teacher)
            for layer in d.layers_of(student):
                layer.mlp.down_proj.weight.mul_(0.7)
            ids = torch.randint(0, 32, (16, 9))
            weights = torch.ones_like(ids, dtype=torch.float32)
            weights[0] = 0
            base = d.backbone_of(student)
            before = base(ids, False).last_hidden_state
            original = d.remember(student)
            fits = d.refit(teacher, student, ids, weights)
            self.assertTrue(
                torch.equal(fits["local"][0][0][2], fits["aligned"][0][0][2])
            )
            self.assertFalse(
                torch.equal(fits["local"][0][-1][2], fits["aligned"][0][-1][2])
            )
            self.assertTrue(torch.equal(before, base(ids, False).last_hidden_state))
            for weights, stats in fits.values():
                self.assertEqual(stats[0][0], 0)
                self.assertGreater(stats[1][0], 0)
                self.assertTrue(all(row[2] < row[1] for row in stats))
                with d.w.patch(student, weights, range(3)):
                    after = base(ids, False).last_hidden_state
                self.assertFalse(torch.equal(before, after))
                d.restore(student, weights)
                self.assertTrue(torch.equal(after, base(ids, False).last_hidden_state))
                d.restore(student, original)
                self.assertTrue(torch.equal(before, base(ids, False).last_hidden_state))

    @torch.inference_mode()
    def test_native_structure(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        def build(width):
            cfg = Ministral3Config(
                vocab_size=128,
                hidden_size=32,
                intermediate_size=width,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                pad_token_id=0,
            )
            return SimpleNamespace(model=Ministral3ForCausalLM(cfg).eval())

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(187)
            teacher = build(48)
            student = copy.deepcopy(teacher)
            cut = [(a[:32], b[:32], c[:, :32]) for a, b, c in d.remember(student)]
            d.restore(student, cut)
            ids = torch.randint(1, 127, (8, 14))
            importance = torch.ones_like(ids, dtype=torch.float32)
            importance[0] = 0
            importance[1:5] = 0.5
            fit = d.refit(teacher, student, ids, importance)
            tests = [(ids, torch.tensor([7] * 8), torch.tensor([7] * 8))]
            original = d.w.probs(student, tests)
            for edit, stats in fit.values():
                self.assertTrue(stats[-1][0] > 0)
                with d.w.patch(student, edit, [0, 1]):
                    changed = d.w.probs(student, tests)
                d.restore(student, edit)
                self.assertTrue(torch.equal(changed, d.w.probs(student, tests)))
                d.restore(student, cut)
                self.assertTrue(torch.equal(original, d.w.probs(student, tests)))

    def test_queue(self):
        import trace_deploy as deploy
        from work_curve import candidates

        jobs = {j.key: j for j in deploy.jobs()}
        for key, arm in deploy.CORRECTIONS.items():
            self.assertIn(d.name(arm), candidates())
            convert = jobs["trace-convert-" + key]
            direct = jobs["trace-direct-" + key]
            self.assertIn(d.done(arm), convert.requires)
            self.assertIn(convert.marker, direct.requires)
            self.assertIn(direct.marker, jobs["trace-long-" + key].requires)
        self.assertIn(d.w.done(d.BASE), d.job().requires)

    def test_fresh_and_paired(self):
        xs = d.examples()
        prior = {
            q.prompt
            for q in questions() + d.w.questions("fit") + d.w.questions("check")
        }
        self.assertEqual(len({q.prompt for q in xs} - prior), 64)
        for a, b in zip(xs[::2], xs[1::2], strict=True):
            self.assertEqual(a.uid[:-1], b.uid[:-1])
            self.assertNotEqual(a.answer, b.answer)

    def test_forced_end_token(self):
        def encode(s, add_special_tokens):
            return {"a": [5], "b": [6, 7], "[/THINK]Response:": d.END}[s]

        tok = SimpleNamespace(encode=encode, eos_token_id=2, pad_token_id=11)
        test = SimpleNamespace(tok=tok)
        cases = [SimpleNamespace(answer=s) for s in ("a", "b")]
        with patch.object(d, "examples", return_value=cases):
            batches = d.candidate_batches(
                test, [([[1], [9, 8]], [[17], [13]])], device="cpu"
            )
        inputs, queries, lengths = batches[0]
        self.assertEqual(lengths, [2, 3, 3, 2])
        self.assertEqual(inputs[0].tolist()[:6], [1, 17, *d.END, 5])
        self.assertEqual(
            queries.T.tolist()[:5],
            [[0, 4, 5], [0, 5, 2], [1, 4, 6], [1, 5, 7], [1, 6, 2]],
        )
        self.assertEqual(queries.T.tolist()[-2:], [[3, 5, 5], [3, 6, 2]])

    def test_guard_invalid_data(self):
        meta = {
            "spec": {},
            "arm": "local",
            "layers": [[1.0, 2.0, 1.0]] * 26,
            "effects": {k: [[0.1, 0.9]] * 64 for k in ["initial", *d.w.BLOCKS]},
            "decisions": {k: [1.0] * 64 for k in ["reference", "initial", "all"]},
        }
        d.check_data(meta, "local", {})
        import drift_report

        self.assertEqual(drift_report.successes([1, 1, 1, 0, 0, 0, -1, 1]), {0})
        clone = copy.deepcopy(meta)
        layers, swaps, forced = drift_report.tables({"local": meta, "aligned": clone})
        self.assertEqual([len(layers), len(swaps), len(forced)], [8, 18, 8])
        clone["decisions"]["reference"][0] = -1.0
        with self.assertRaises(ValueError):
            drift_report.tables({"local": meta, "aligned": clone})
        meta["decisions"]["all"][1] = float("nan")
        with self.assertRaises(ValueError):
            d.check_data(meta, "local", {})
