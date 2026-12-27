"""Train-only earlier-letter readouts, independent controls and reversible probes."""

import importlib.util
import re
import unittest
from collections import Counter
from string import ascii_uppercase
from types import SimpleNamespace
from unittest.mock import patch

import torch

import route_projection as probe
import route_targets as earlier
from depth_fit import FIT
from host_snapshot import fingerprint
from relay_study import DIRECT, panel


def examples():
    return [{"user": q.prompt, "system": DIRECT, "gold": q.gold} for q in panel(FIT)]


class EarlierTests(unittest.TestCase):
    def test_supervision_pairs_same_route_and_preserves_errors(self):
        rows = examples()
        rows[0]["gold"] = "Z" if rows[0]["gold"] != "Z" else "Y"
        linked = earlier.assignments(rows, "linked")
        rotated = earlier.assignments(rows, "rotated")
        endpoint = earlier.assignments(rows, "endpoint")
        self.assertEqual(earlier.description(linked)["counts"], [192, 96])
        for i, r in enumerate(rows):
            _, k = divmod(i, 9)
            for j, stop in enumerate(earlier.STOPS):
                if k // 3 <= j:
                    self.assertEqual(
                        [linked[i][j], rotated[i][j], endpoint[i][j]], [-100] * 3
                    )
                    continue
                prior = i // 9 * 9 + j * 3
                for v, expected in (
                    (linked, prior + k % 3),
                    (rotated, prior + (k + 1) % 3),
                    (endpoint, i),
                ):
                    self.assertEqual(ascii_uppercase[v[i][j]], rows[expected]["gold"])
        self.assertEqual(Counter(map(tuple, linked)), Counter(map(tuple, rotated)))
        self.assertEqual(earlier.assignments(rows[::-1], "linked"), linked[::-1])
        self.assertEqual(
            earlier.description(earlier.assignments(rows[1:], "linked"))["counts"],
            [186, 96],
        )
        with self.assertRaises(ValueError):
            earlier.assignments(rows + rows[:1], "linked")
        with self.assertRaises(KeyError):
            earlier.assignments(
                [dict(rows[0], user=panel("depth_final")[0].prompt)], "linked"
            )

    def test_projection_only_moves_one_component_and_cleans_up(self):
        torch.manual_seed(71)
        x = torch.randn(12, 5, 16)
        donor = torch.arange(12).view(4, 3).roll(1, dims=1).flatten()
        w = torch.randn(12, 16)
        d, r = probe.basis(w, donor, torch.randn_like(w))
        m = torch.nn.Identity()
        with probe.swap(m, donor, d, d):
            y = m(x)
        with probe.swap(m, donor, d, r):
            z = m(x)
        torch.testing.assert_close((y[:, -1] * d).sum(-1), (x[donor, -1] * d).sum(-1))
        torch.testing.assert_close(((z - x)[:, -1] * d).sum(-1), torch.zeros(12))
        torch.testing.assert_close((y - x).norm(dim=2), (z - x).norm(dim=2))
        self.assertTrue(y[:, :-1].equal(x[:, :-1]))
        self.assertIs(m(x), x)
        self.assertEqual(len(m._forward_hooks), 0)

    @unittest.skipUnless(
        importlib.util.find_spec("transformers")
        and importlib.util.find_spec("transformers.models.ministral3"),
        "Requires Ministral3",
    )
    def test_auxiliary_gradient_precedes_target_and_probe_restores(self):
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3Config,
            Ministral3ForCausalLM,
        )

        class Tokenizer:
            def encode(self, s, add_special_tokens=False):
                return [ascii_uppercase.index(s.strip()) + 3]

        def encode(tok, row):
            question = row["user"]
            letter = re.search(r"Start at ([A-Z])", question)[1]
            n = int(re.search(r"first ([246]) steps", question)[1])
            return [1, *tok.encode(letter), 30 + n, 41], [*tok.encode(row["gold"]), 2]

        cfg = Ministral3Config(
            vocab_size=64,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_hidden_layers=8,
            intermediate_size=64,
            max_position_embeddings=262144,
            tie_word_embeddings=True,
            pad_token_id=0,
        )
        torch.manual_seed(382)
        engine = SimpleNamespace(
            model=Ministral3ForCausalLM(cfg).eval(), tok=Tokenizer()
        )
        net = engine.model.requires_grad_(False)
        before = fingerprint(net)
        rows = examples()[:18]
        info = {
            "arm": "linked",
            "mode": "plain",
            "start": 2,
            "internal": earlier.description(earlier.assignments(rows, "linked")),
        }
        x = torch.tensor([encode(engine.tok, r)[0] + [3] for r in rows])
        net.model.layers[2].self_attn.v_proj.weight.requires_grad_(True)
        with (
            patch("transfer.encode", side_effect=encode),
            earlier.guidance(engine, info, rows) as loss,
        ):
            net.model(x, use_cache=False)
            a = loss(list(range(18)), None, torch.empty(36))
            a.backward()
            self.assertGreater(
                net.model.layers[2].self_attn.v_proj.weight.grad.norm().item(), 0
            )
            x[:, -1] = 5
            net.model(x, use_cache=False)
            b = loss(list(range(18, 36)), None, torch.empty(36))
            self.assertEqual(a.item(), b.item())
        with patch.object(probe, "encode", side_effect=encode):
            results = probe.measure(engine, 2)
            self.assertEqual([len(v) for v in results.values()], [16, 16])
        self.assertEqual(before, fingerprint(net))
        self.assertFalse(any(m._forward_hooks for m in net.modules()))

    def test_probe_depends_on_model_reload(self):
        from campaign import plan
        from width_study import SEEDS

        jobs = {j.key: j for j in plan()}
        for seed in SEEDS:
            for arm in probe.MODELS:
                job = jobs[f"route-projection-{seed}-{arm}"]
                reload = jobs["check-steps-" + probe.label(seed, arm)]
                self.assertIn(reload.marker, job.requires)
