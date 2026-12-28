"""Check depth adaptation, actual weight replacement, rollback and panel integrity."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

import transfer_exchange as u


def panel(sites, count):
    return {
        "energy": [1.0] * count,
        "cut": [4.0] * count,
        "layers": {str(i): [[1.0] * count, [float(i + 1)] * count] for i in sites},
    }


class ExchangeTransfer(unittest.TestCase):
    def test_depth_and_discovery(self):
        self.assertEqual(u.ranges(26), u.x.RANGES)
        self.assertEqual(u.ranges(34), ((0, 8), (8, 17), (17, 25), (25, 34)))
        self.assertEqual(u.ranges(40), ((0, 10), (10, 20), (20, 30), (30, 40)))
        self.assertRaises(ValueError, u.ranges, 7)
        for depth in (26, 34, 40):
            first = panel(range(depth), 16)
            plans = u.selections(first, depth)
            self.assertFalse(set(plans["selected"]) & set(plans["quiet"]))
            self.assertEqual(plans["plain"], [a for a, b in u.ranges(depth)])
            second = panel(plans["selected"] + plans["quiet"], 32)
            data = {
                "discover": first,
                "repeat": second,
                "plans": plans,
                "losses": dict.fromkeys(plans, [4.0] * 32),
            }
            u.validate_scan(data, depth)
            second["layers"][str(plans["selected"][0])][0][0] = float("inf")
            self.assertRaises(ValueError, u.validate_scan, data, depth)

    def test_fit_and_reversible_install(self):
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(71434)
            layers = [
                SimpleNamespace(
                    mlp=SimpleNamespace(down_proj=torch.nn.Linear(9, 6, bias=False))
                )
                for i in range(4)
            ]
            weights = [l.mlp.down_proj.weight for l in layers]
            training = [(torch.randn(10, 9), torch.randn(10, 6)) for _ in weights]
            expected = [
                u.x.r.fit(a, w, b) for w, (a, b) in zip(weights, training, strict=True)
            ]
            fitted = u.fit(layers, training)
            self.assertEqual(training, [None] * 4)
            for a, b in zip(fitted, expected, strict=True):
                self.assertTrue(torch.equal(a, b))
            with (
                self.assertRaisesRegex(RuntimeError, "interrupt"),
                u.install(layers, fitted, [1, 3]),
            ):
                for i, l in enumerate(layers):
                    target = expected[i] if i in (1, 3) else weights[i]
                    self.assertTrue(torch.equal(l.mlp.down_proj.weight, target))
                raise RuntimeError("interrupt")
            with self.assertRaises(ValueError), u.install(layers, fitted, [2, 2]):
                self.fail()
            fitted[3] = fitted[3][:, :1]
            with self.assertRaises(ValueError), u.install(layers, fitted, [1, 3]):
                self.fail()
            for w, l in zip(weights, layers, strict=True):
                self.assertIs(w, l.mlp.down_proj.weight)

    def test_scan_replays_after_fresh_fit_and_restores_full_checkpoint(self):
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
            num_hidden_layers=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
        )
        with torch.no_grad(), torch.random.fork_rng(devices=[]), ExitStack() as ctx:
            torch.manual_seed(71436)
            engine = SimpleNamespace(model=Ministral3ForCausalLM(cfg).eval(), tok=None)
            before = {k: v.clone() for k, v in engine.model.state_dict().items()}
            original = u.tr.count(engine)
            base = {"layers": 8, "hidden": 16, "width": 64, "keep": 48}
            info = {
                "original": original,
                "narrowed": original - 3 * 8 * 16 * 16,
                "scores": {"cut": None},
            }
            ids = torch.randint(3, 60, (8, 18))
            pts = (torch.arange(8).repeat(2), torch.tensor([16] * 8 + [17] * 8))
            batch = ids, pts, torch.tensor([[4, 5]] * 8)
            panels = {
                name: (
                    torch.randint(3, 60, (n, 18)),
                    (torch.arange(n), torch.full((n,), 17)),
                )
                for name, n in (("discover", 32), ("repeat", 64))
            }
            fixture = {
                "answers": {
                    "seconds": 1.0,
                    "rows": [[q.uid, "bad", 3, True] for q in u.answers.cases()],
                }
            }
            for mod, key, value in (
                (u.tr, "config", base),
                (u.tr, "checked", info),
                (u.tr.p, "compare", None),
                (u.tr, "batches", dict.fromkeys(["fit", "checked", "direct"], batch)),
                (u.x, "panels", panels),
                (u, "exact_inputs", None),
                (u.x.t, "calibration", (ids, pts)),
                (u, "generate", fixture),
            ):
                ctx.enter_context(patch.object(mod, key, return_value=value))
            scan = u.trial("student", engine)
            u.validate_scan(scan, 8)
            result = u.trial("student", engine, scan)
            self.assertEqual(set(result), set(u.ARMS))
            scan["losses"]["selected"][0] += 1
            with self.assertRaisesRegex(ValueError, "generation do not match"):
                u.trial("student", engine, scan)
            for key, tensor in engine.model.state_dict().items():
                self.assertTrue(torch.equal(before[key], tensor), key)

    def test_dependencies(self):
        import campaign

        jobs = list(campaign.plan())
        ix = {job.key: i for i, job in enumerate(jobs)}
        self.assertEqual(len(jobs), len(ix))
        for role in u.tr.LABELS:
            scan = u.job(role)
            live = u.job(role, "generation")
            self.assertLess(ix[u.r.job(role).key], ix[scan.key])
            self.assertLess(ix[scan.key], ix[live.key])
            self.assertLess(ix["exchange-answer-teacher"], ix[live.key])
            self.assertIn(scan.marker, live.requires)
            self.assertIn(u.answers.marker("teacher"), live.requires)

    def test_aggregate_uses_teacher_overlap_and_own_cut(self):
        import transfer_exchange_report as rep

        def sample(ids):
            cases = u.answers.cases()
            rows = [
                [q.uid, q.answer if i // 2 in ids else "wrong", 5, True]
                for i, q in enumerate(cases)
            ]
            return {"answers": {"rows": rows, "seconds": 1.0}}

        trials = {
            "intact": sample([0, 1]),
            "cut": sample([0, 2]),
            "selected": sample([1, 2, 4]),
        }
        actual = list(rep.outcomes(trials, {0, 1, 3}))
        self.assertEqual(actual[-1], ["selected", 6, 3, 1, 1, 2, 1, 1, 2])
