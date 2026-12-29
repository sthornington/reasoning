from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import rule_anchor_narrow as n
import rule_anchor_report as report
import rule_anchor_trial as t


class Physical(TestCase):
    def test_cut_and_channel_map(self):
        ids = n.keep_ids([0, 1, 2, 5, 8, 10, 14, 22, 32])
        self.assertEqual(len(ids), 6144)
        self.assertEqual(ids[:2], [768, 769])
        self.assertEqual(len(set(ids)), len(ids))
        self.assertRaises(ValueError, n.keep_ids, list(range(9)))
        self.assertEqual(n.parameters("slice"), 589824)
        self.assertEqual(n.parameters("shield"), 15335424)
        self.assertEqual(n.parameters("core") * 2, n.parameters("shield"))
        self.assertRaises(ValueError, n.path, "bare")

    def test_normalized_ridge_and_projection(self):
        import torch

        torch.manual_seed(110)
        x = torch.randn(30, 24)
        y = torch.randn(30, 8)
        q, _ = torch.linalg.qr(torch.randn(24, 6))
        for space in (None, q):
            pair = n.solve(x, y, space, 8)
            z = x / x.norm(dim=1, keepdim=True)
            if space is not None:
                self.assertLess(
                    (pair[0].float() @ q).norm() / pair[0].float().norm(), 0.001
                )
                z = n.anchor.project(z, q)
            target = n.GAIN * y / x.norm(dim=1, keepdim=True)
            rhs = z.T @ target
            exact = torch.linalg.solve(z.T @ z + n.RIDGE * torch.eye(24), rhs)
            a, b = pair
            self.assertLess(
                (2 * a.float().T @ b.float().T - exact).norm() / exact.norm(), 0.001
            )
        self.assertRaises(ValueError, n.solve, x * 0, y, None, 8)
        permuted = n.basis_for(q, "shuffle", 4)
        self.assertTrue(torch.equal(permuted, n.basis_for(q, "shuffle", 4)))
        self.assertFalse(torch.equal(permuted, n.basis_for(q, "shuffle", 5)))

    def test_live_hooks_and_replay(self):
        import torch
        from torch import nn

        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.post_attention_layernorm = nn.LayerNorm(40)
                self.expand = nn.Linear(40, 80)
                self.mlp = nn.Module()
                self.mlp.down_proj = nn.Linear(80, 40, bias=False)

            def forward(self, x):
                state = self.post_attention_layernorm(x)
                features = self.expand(state).tanh()
                return x + self.mlp.down_proj(features)

        class Body(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([Layer(), Layer()])

            def forward(self, input_ids, use_cache):
                for layer in self.layers:
                    input_ids = layer(input_ids)
                return input_ids

        torch.manual_seed(29)
        layers = Body().eval()
        engine = SimpleNamespace(model=SimpleNamespace(model=layers))
        batch = (torch.randn(1, 40, 40),)
        other = (torch.randn(1, 40, 40),)
        pts = (torch.zeros(40, dtype=torch.long), torch.arange(40))
        with torch.no_grad(), patch.object(n, "LAYERS", [0, 1]):

            def run(b, **args):
                return n.visit(engine, b, pts, **args)

            bare = run(batch)[0]
            target = [x + 0.1 * torch.randn_like(x) for x in bare]
            spaces = []
            core_states, core, _ = run(batch, name="core", target=target, spaces=spaces)
            self.assertEqual(len(spaces), 2)
            self.assertLess(
                (core_states[0] - target[0]).norm(), (bare[0] - target[0]).norm()
            )
            ref = run(other)[0]
            for method in n.DOUBLE:
                states, params, info = run(
                    other, name=method, target=ref, base=core, spaces=spaces
                )
                with TemporaryDirectory() as tmp:
                    loaded = n.fit.down_lora.export(
                        n.m.base.tensors.library(),
                        Path(tmp) / "test.gguf",
                        params,
                        layers=n.LAYERS,
                        alpha=4 * n.RANK,
                    )
                with n.fit.attach(engine, n.LAYERS, loaded):
                    replay = run(other)[0]
                    native = run(batch)[0]
                for i in n.LAYERS:
                    self.assertTrue(torch.equal(states[i], replay[i]))
                    self.assertTrue(torch.equal(params[i][0][: n.RANK], core[i][0]))
                    if method == "shield":
                        self.assertLess(info[i][1], 0.001)
                        self.assertLess(
                            (native[i] - core_states[i]).norm() / core_states[i].norm(),
                            0.001,
                        )
                self.assertTrue(torch.equal(run(batch)[0][-1], bare[-1]))

    def test_manifest_and_table(self):
        files = {
            name: {
                "sha256": name,
                "bytes": 2 * n.parameters(name) + 512,
                "layers": [] if name == "slice" else [[0.5, 0.0004] for _ in n.LAYERS],
            }
            for name in n.ARMS[1:]
        }
        observations = {name: [([1, 2, 3], [1, 2, 3])] * 4 for name in n.ROLES}
        record = {"files": files, "predictions": n.diagnostic(observations)}
        n.validate(record)
        with (
            patch.object(n, "DONE", SimpleNamespace(exists=lambda: True)),
            patch.object(n, "config", return_value={"bytes": 10, "parameters": 20}),
            patch.object(n, "checked", return_value=record),
        ):
            lines = report.narrower()
            self.assertTrue(
                any("shield" in line and "15,335,444" in line for line in lines)
            )
        files["shield"]["layers"][9][1] = 0.02
        self.assertRaises(ValueError, n.validate, record)
        files["shield"]["layers"][9][1] = 0.0002
        record["predictions"]["bare"]["native-fit"][2] = 1
        self.assertRaises(ValueError, n.validate, record)

    def test_shared_runtime_and_rollback(self):
        jobs = [
            *t.deployments(n, t.NARROW_RESET),
            *(t.job(a, "locked") for a in n.ARMS),
        ]
        self.assertEqual(len({j.marker for j in jobs}), 26)
        available = {n.DONE}
        internal = {j.marker for j in jobs}
        for job in jobs:
            self.assertTrue(set(job.requires) & internal <= available)
            self.assertIn(n.DONE, job.requires)
            available.add(job.marker)
        for arm in n.ARMS:
            for panel in t.PANELS:
                job = t.job(arm, panel)
                self.assertIn(t.marker(n.PARENT, panel), job.requires)
                if panel in t.live.PANELS:
                    self.assertIn(job.marker, t.job(t.NARROW_RESET, panel).requires)
                if arm != "bare":
                    self.assertIn(t.marker("bare", panel), job.requires)
        self.assertRaises(ValueError, t.marker, t.NARROW_RESET, "fresh")
