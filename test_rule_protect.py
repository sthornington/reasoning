"""Projection choice, gradients and deployment checks on synthetic updates."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import campaign
import rule_protect as p
import rule_protect_report as report


class Protection(unittest.TestCase):
    def test_both_comparisons_stay_together(self):
        zeros = {"margin": [0.0] * 48}
        changed = {"margin": [4.0, 0.5, -2.0, -0.5] * 12}
        self.assertEqual(report.effects(zeros, changed), (1.0, 0.0))
        self.assertEqual(report.interval(zeros, changed, 100), "+1.000 to +1.000")
        self.assertRaises(ValueError, report.effects, zeros, {"margin": [0.0] * 46})

    def test_predictions_aligned_by_topic_and_comparison(self):
        import gate_trial as g

        cases = sorted(
            (q for q in g.panel() if q["condition"] == "card"),
            key=lambda q: (q["name"], q["above"]),
        )
        first = cases[0]
        data = {
            "rows": [
                {
                    "uid": q["uid"],
                    "actions": [["web", q["month"], 1]]
                    if q == first
                    else [["answer", "", 1]],
                }
                for q in g.panel()
            ]
        }
        scores = {"first": {(first["name"], "card", first["above"])}, "minimal": set()}
        with (
            patch.object(g, "checked_run", return_value=(scores, data)),
            patch.object(
                g, "marker", return_value=SimpleNamespace(exists=lambda: True)
            ),
            patch.dict(report.LABELS, {"base": "Base"}, clear=True),
        ):
            results = list(report.calls({"base": {"start": [True] + [False] * 47}}))
            self.assertEqual(results, ["| Base | 1 | 1 | 1 | 0 | 1 | 0 |"])
            for k in (*p.r.PROTECT, *p.r.MATCH):
                scores_for_edit = {k: {"all": {"start": [True] + [False] * 47}}}
                self.assertEqual(
                    list(report.calls(scores_for_edit, {k: "Edit"})),
                    ["| Edit | 1 | 1 | 1 | 0 | 1 | 0 |"],
                )
            scores["first"].clear()
            with self.assertRaises(ValueError):
                list(report.calls({"base": {"start": [True] + [False] * 47}}))

    def test_gradients_use_all_prompts_and_live_later_layers(self):
        rng = torch.Generator().manual_seed(98)

        def random(*shape):
            return torch.randn(*shape, generator=rng) / 4

        # Two simple down projections. The second adapter amplifies the
        # derivative of the first. Missing and supplied rows differ.
        projectors = [torch.nn.Identity(), torch.nn.Identity()]
        body = SimpleNamespace(
            layers=[
                SimpleNamespace(mlp=SimpleNamespace(down_proj=v)) for v in projectors
            ]
        )

        def forward(obj, batch):
            v, pos = batch
            for layer in obj.layers:
                v = layer.mlp.down_proj(v)
            return v[pos]

        def head(v):
            return torch.stack([v[:, 0] + 8, v[:, 1] - 8, v[:, 2], v[:, 2] - 1], dim=1)

        batch = random(48, 3, 8), (torch.arange(48), torch.arange(48) % 3)
        eye = torch.eye(8)
        pairs = [(eye, eye / 2), (eye, eye / 4)]
        with (
            patch.object(p.s.x, "forward", forward),
            patch.object(p, "margin", lambda logits: real_margin(logits, (0, 1))),
            torch.no_grad(),
        ):
            got = p.gradients(body, head, batch, [0, 1], pairs, [(eye, eye)] * 2)
        for i in (0, 1):
            x = batch[0][batch[1]][i::2].mean(0)
            expected = x[:, None] * (eye[0] - eye[2])
            torch.testing.assert_close(got[0, i].float(), 1.5 * expected)
            torch.testing.assert_close(got[1, i].float(), expected)
        for module in projectors:
            self.assertFalse(module._forward_hooks)
        z = random(12, 4)
        self.assertEqual(
            p.margin(z, (0, 1)).tolist(), p.web.measure(z, (0, 1))["margin"]
        )

    def test_direction_independent_of_lora_coordinates(self):
        gen = torch.Generator().manual_seed(773)

        def rand(*shape):
            return torch.randn(*shape, dtype=torch.double, generator=gen)

        a, b, c = rand(8, 27), rand(19, 8), rand(8, 8) + 7 * torch.eye(8)
        action = rand(2, 19, 19)
        weights = []
        for pair in ((a, b), (c @ a, b @ c.inverse())):
            q, w = p.basis(pair)
            grads = q.T @ action @ q
            fresh, info = p.project(pair, (q, w), grads)
            p.validate_predictions(info)
            weights.append({k: y.double() @ x.double() for k, (x, y) in fresh.items()})
            for k, (x, y) in fresh.items():
                self.assertEqual((x.shape, y.shape), ((7, 27), (19, 7)))
                self.assertLess(info[k]["error"], 0.002)
        for k in p.r.PROTECT:
            torch.testing.assert_close(weights[0][k], weights[1][k])
        self.assertRaises(ValueError, p.basis, (a, b * 0))

    def test_correct_sign_and_controls(self):
        pair = (
            torch.diag(torch.arange(1, 9, dtype=torch.double)),
            torch.eye(8, dtype=torch.double),
        )
        missing = torch.diag(
            torch.tensor(
                [3.0, 1.0, 0.0, -5.0, -2.0, 2.0, -4.0, -1.0], dtype=torch.double
            )
        )
        seen = torch.zeros_like(missing)
        seen[6, 6] = 3
        missing[1, 4] = -100
        missing[4, 1] = 100
        values, info = p.project(pair, p.basis(pair), [missing, seen])
        p.validate_predictions(info)
        for k, j in ((p.SEARCH, 6), (p.NEUTRAL, 2), (p.ENERGY, 0)):
            x, y = values[k]
            expect = pair[0].clone()
            expect[j, j] = 0
            torch.testing.assert_close(
                y.double() @ x.double(), expect, atol=0.01, rtol=0
            )
        self.assertEqual(info[p.SEARCH]["missing"], 4)
        self.assertEqual(info[p.SEARCH]["seen"], -3)
        info[p.SEARCH]["missing"] = -100
        self.assertRaises(ValueError, p.validate_predictions, info)

    def test_search_queue_and_references(self):
        tasks = list(campaign.plan())
        job = p.job()
        self.assertNotIn(p.r.marker("teacher"), job.requires)
        self.assertIn(p.f.marker(p.PARENT), job.requires)
        for k in p.r.PROTECT:
            checks = [t for t in tasks if t.key.endswith("-" + k)]
            self.assertEqual(len(checks), 10)
            self.assertIn(job.marker, checks[0].requires)
            self.assertGreater(tasks.index(checks[0]), tasks.index(job))
            self.assertEqual(p.f.marker(k), job.marker)
            self.assertRaises(ValueError, p.f.configuration, k)
            self.assertIn(
                checks[0].marker, next(t for t in checks if "rename" in t.key).requires
            )


real_margin = p.margin
