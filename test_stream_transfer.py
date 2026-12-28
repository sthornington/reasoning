"""Exercise the three fits, reversible channel removal and checkpoint controls."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import stream_transfer as s


class Transfer(unittest.TestCase):
    def test_partner_assignments(self):
        import stream_pairing as control

        x = torch.arange(256 * 5).reshape(256, 5).float()
        self.assertTrue(torch.equal(control.regroup(x, 0), s.p.split_error(x)[0]))
        for k in control.SHIFTS.values():
            actual = control.regroup(x, k)
            for i in range(0, 256, 2):
                j = i // 16 * 16 + (i + 2 * k) % 16 + 1
                self.assertNotEqual(i + 1, j)
                self.assertTrue(torch.equal(actual[i], (x[i] + x[j]) * 0.5))
                self.assertTrue(torch.equal(actual[i], actual[j]))
            self.assertTrue(torch.equal(x.sum(0), actual.sum(0)))
        self.assertRaises(ValueError, control.regroup, x[:128], 1)

    def test_replication_runs_baselines_first(self):
        import campaign
        import work_repeat as r

        plan = list(campaign.plan())
        order = {w.key: i for i, w in enumerate(plan)}
        self.assertEqual(len(plan), len(order))
        for arm in s.p.FILES:
            target = order["work-repeat-" + arm]
            self.assertLess(order["layer-reserve-" + arm], target)
            for model in (r.z.t.INTACT, r.z.t.BASE, "teacher"):
                self.assertLess(order["work-repeat-" + model], target)

    def test_selection(self):
        x = torch.tensor([[1, 2, 0, 1], [2, 1, 0, 1]])
        w = torch.tensor([[1, 2, 4, 2]])
        first = s.select(x, w, 2, 12)
        self.assertEqual(first["cut"].tolist(), [1, 3])
        self.assertEqual(
            first["random"].tolist(), s.select(x, w, 2, 12)["random"].tolist()
        )
        self.assertRaises(ValueError, s.select, x, w, 4, 12)
        self.assertRaises(ValueError, s.select, x, w[:, :3], 1, 12)

    def test_checkpoint_controls(self):
        jobs = list(s.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 3)
        self.assertEqual(len({s.config(k)["tokens"] for k in s.SIZES}), 1)
        for k in s.SIZES:
            cfg = s.config(k)
            self.assertEqual(4 * cfg["keep"], 3 * cfg["width"])
            self.assertEqual(cfg["rank"], 8)

    def test_replay_and_rollback(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        cfg = Ministral3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(s, "ROOT", Path(tmp)),
            torch.no_grad(),
            torch.random.fork_rng(devices=[]),
        ):
            torch.manual_seed(722536)
            role = "student"
            s.marker(role).parent.mkdir()
            engine = SimpleNamespace(model=Ministral3ForCausalLM(cfg).eval())
            before = {k: v.clone() for k, v in engine.model.state_dict().items()}
            specs = {
                **s.config(role),
                "layers": 3,
                "hidden": 16,
                "width": 64,
                "keep": 48,
            }
            data = {
                key: s.p.batch(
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
            result = s.experiment(role, engine, specs, data)
            s.validate(role, specs, result)
            import stream_pairing as control

            pairs = control.experiment(role, engine, specs, data["fit"], data["direct"])
            control.validate(role, specs, pairs)
            self.assertAlmostEqual(
                pairs["alignment"]["common"], s.geom.summarize(result["geometry"])[3]
            )
            pairs["scores"]["next"]["hits"].append(64)
            self.assertRaises(ValueError, control.validate, role, specs, pairs)
            indices = [torch.arange(48) for _ in range(3)]
            indices[-1][1] = 0
            with (
                self.assertRaises(ValueError),
                s.sliced(s.core.layers_of(engine), indices, specs),
            ):
                self.fail("Repeated channel accepted")
            for k, v in engine.model.state_dict().items():
                self.assertTrue(torch.equal(before[k], v))
            result["narrowed"] += 1
            self.assertRaises(ValueError, s.validate, role, specs, result)
            result["narrowed"] -= 1
            s.path(role, "change").write_bytes(b"x")
            self.assertRaises(ValueError, s.validate, role, specs, result)
