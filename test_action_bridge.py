"""Causal adapter mapping, template controls and work replay invariants."""

import unittest
from types import SimpleNamespace

import torch

import action_bridge as a
import gate_boundary as b
import gate_prefix as p


class Replay(unittest.TestCase):
    def test_stopping_and_matched_suffixes(self):
        self.assertEqual(b.split([18, 35, 23, 2]), ([18], "closed"))
        self.assertEqual(b.split([2]), ([], "early"))
        self.assertEqual(b.split([9] * b.policy.CAP)[1], "limit")
        for t in ([], [1], [2, 2], [8] * (b.policy.CAP + 1)):
            self.assertRaises(ValueError, b.split, t)
        original = list(range(10, 34))
        self.assertEqual(p.variant(original, "first4")[:-3], original[:4])
        self.assertEqual(p.variant(original, "last4")[:-3], original[-4:])
        self.assertEqual(p.variant(original, "reverse")[:-3], original[::-1])
        self.assertEqual(p.variant(original, "full"), p.variant(original, "repeat"))
        self.assertEqual(p.variant(original, "full")[:-2], p.variant(original, "bare"))
        self.assertEqual(p.variant(original, "empty"), [35, 6566, 1058])
        self.assertRaises(ValueError, p.variant, original, "unknown")

    def test_charge_discarded_and_inserted_tokens(self):
        class Engine:
            def __init__(self, tokens):
                self.tokens = tokens

            def complete(self, ids, limit):
                self.ids = ids
                return [{"tokens": self.tokens} for _ in ids]

            def decode(self, reply, limit):
                return "done", len(self.tokens) - 1, True

        reader = b.Reader.__new__(b.Reader)
        reader.generate_work = reader.label = True
        reader.actions, reader.first = [], []
        reader.states = b.Counter()
        reader.long = Engine([99, 35, 19, 2])
        reader.direct = Engine([18, 2])
        self.assertEqual(reader.batch([[34]]), [("done", 9, True)])
        self.assertEqual(reader.direct.ids, [[34, 99, *b.policy.END]])
        self.assertEqual(reader.states, {"closed": 1})


class Mapping(unittest.TestCase):
    def test_center_and_guard(self):
        gen = torch.Generator().manual_seed(7717)
        x, y = torch.randn(2, 12, 128, generator=gen)
        matrix = torch.randn(8, 128, generator=gen)
        target = a.center((y - x) @ matrix.T)
        z = a.correction(x, y, matrix)
        self.assertEqual(z.shape, matrix.shape)
        self.assertLess(float((x @ z.T - target).norm()), 0.08 * float(target.norm()))
        self.assertLess(float((y @ z.T).norm()), 0.08 * float(target.norm()))
        self.assertLess(float(a.center(torch.ones_like(x)).abs().max()), 1e-6)
        self.assertRaises(ValueError, a.center, x[:4])
        self.assertTrue(
            torch.equal(a.correction(x, x, matrix), torch.zeros_like(matrix))
        )

    def test_hook_on_last_position_and_rollback(self):
        model = torch.nn.Identity()
        layer = SimpleNamespace(mlp=SimpleNamespace(down_proj=model))
        x = torch.zeros((3, 4, 2))
        ends = torch.tensor([0, 2, 3])
        y = torch.tensor([[1.0, 0.0], [2.0, 1.0], [3.0, 2.0]])
        f = torch.eye(2)
        with a.inject([layer], ends, {0: y * 0}, {0: y}, [(f, f)], [0]):
            result = model(x)
            self.assertTrue(
                torch.equal(
                    result[torch.arange(3), ends], a.center(y) * (a.d.ALPHA / a.d.RANK)
                )
            )
            self.assertEqual(int(result.count_nonzero()), 4)
        self.assertFalse(model._forward_hooks)
        self.assertTrue(torch.equal(model(x), x))

    def test_selection_and_weakest_action(self):
        groups = a.select(list(range(26)))
        self.assertEqual(groups["best"], [22, 23, 24, 25])
        self.assertFalse(set(groups["best"]) & set(groups["random"]))
        tokens = {k: {i} for i, k in enumerate(a.LABELS)}
        labels = ["FACT", "WEB", "NO"] * 12
        logits = torch.zeros((36, 5))
        for i, label in enumerate(labels):
            logits[i, next(iter(tokens[label]))] = 3
        logits[0, 1] = 5
        logits[5, 4] = 6
        s = a.score(logits, labels, tokens)
        self.assertEqual(s["weakest"], [-2.0] + [3.0] * 11)
        self.assertEqual(s["counts"], [11, 12, 11])
        self.assertEqual(s["all"], 10)


class Pipeline(unittest.TestCase):
    @torch.no_grad()
    def test_tiny_model_selection_refit_and_restore(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        cfg = Ministral3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=48,
            num_hidden_layers=26,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
        )

        def encode(text, **kwargs):
            return [2 * a.LABELS.index(text.strip()) + 5 + int(text.startswith(" "))]

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(76319)
            engine = SimpleNamespace(
                model=Ministral3ForCausalLM(cfg).eval(),
                tok=SimpleNamespace(encode=encode),
            )
            params = [
                (torch.randn(8, 48).half() / 35, torch.randn(16, 8).half() / 35)
                for _ in range(26)
            ]
            inputs = {k: torch.randint(1, 64, (36, 5)) for k in a.SETS}

        def batch(model, name):
            ids = inputs[name]
            labelled = torch.cat([ids, torch.full((36, 2), 13)], 1)
            return (
                (ids, torch.full((36,), 4)),
                (labelled, torch.full((36,), 6)),
                ["FACT", "WEB", "YES"] * 12,
            )

        kind = "intact"
        config = {"source": a.source(kind), "adapter": "test", "width": 48}
        original = [p.clone() for p in engine.model.parameters()]
        with TemporaryDirectory() as temp:

            def file(k):
                return Path(temp) / (k + ".pt")

            def save(g, path, params):
                mats = [tuple(t.clone() for t in pair) for pair in params]
                path.write_bytes(
                    b"".join(t.numpy().tobytes() for pair in mats for t in pair)
                )
                store[path] = mats
                return mats

            store = {}
            save(None, file(a.source(kind)), params)
            with (
                patch.object(a, "batch", batch),
                patch.object(a.f.h, "WEB", (7, 8)),
                patch.object(a.f.h, "FACT", (5, 6)),
                patch.object(a.f, "path", file),
                patch.object(a.d, "export", save),
                patch.object(a.f.r.b, "load_adapter", lambda g, p, *_: store[p]),
            ):
                data = a.experiment(engine, None, config)
                a.validate(config, data)
                self.assertEqual(len(a.intervals(kind, data, a.arms(kind))), 5)
                self.assertEqual(len(data["single"]), 26)
                self.assertEqual(len({m["sha256"] for m in data["edits"].values()}), 3)
                for k in a.arms(kind):
                    altered = store[file(k)]
                    self.assertTrue(
                        all(
                            pair[1].equal(other[1])
                            for pair, other in zip(params, altered, strict=True)
                        )
                    )
                data["selected"]["best"].pop()
                self.assertRaises(ValueError, a.validate, config, data)
        self.assertTrue(
            all(
                p.equal(q)
                for p, q in zip(original, engine.model.parameters(), strict=True)
            )
        )
        self.assertFalse(
            any(
                m._forward_hooks or m._forward_pre_hooks for m in engine.model.modules()
            )
        )


class GeneratedWork(unittest.TestCase):
    def test_token_accounting_and_private_prefix(self):
        import reasoned_action as r

        work = [[[7, 9], 2, "closed"] for _ in range(36)]
        work[0] = [[7] * r.LIMIT, r.policy.CAP, "limit"]
        work[1] = [[], 0, "early"]
        self.assertEqual(
            r.stats(work), {"closed": 34, "early": 1, "capped": 1, "kept": 68 + r.LIMIT}
        )
        self.assertNotIn("output", r.stats(work))
        for wrong in (
            ([35], 1, "closed"),
            ([2], 1, "early"),
            ([7], 2, "closed"),
            ([8], 1, "limit"),
        ):
            self.assertRaises(ValueError, r.check_work, [wrong, *work[1:]])

    def test_missing_evidence_vs_reading(self):
        from gate_guidance import paired_failures

        def make(uid, action, n):
            return {"uid": uid, "actions": [[action, "", n]]}

        qs = [{"uid": i, "need": "read" if i == 2 else "both"} for i in range(4)]
        xs = [
            make(0, "cutoff", 768),
            make(1, "facts", 6),
            make(2, "cutoff", 768),
            make(3, "cutoff", 768),
        ]
        ys = [
            make(0, "answer", 13),
            make(1, "answer", 11),
            make(2, "answer", 9),
            make(3, "facts", 19),
        ]
        self.assertEqual(paired_failures(xs, ys, qs), ["768.0", "13.0", 2, 0, 1])
        self.assertRaises(ValueError, paired_failures, xs, ys[::-1], qs)
