"""Check layer choices, virtual interventions, and deployed file budgets."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import campaign
import capacity_live as deploy
import capacity_mix as c
import capacity_report as report


class FFN(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate_proj = torch.nn.Linear(4, width, bias=False)
        self.up_proj = torch.nn.Linear(4, width, bias=False)
        self.down_proj = torch.nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.down_proj(
            torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
        )


class Block(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = FFN(width)

    def forward(self, x):
        return x + self.mlp(x)


class Body(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = torch.nn.ModuleList(Block(width) for _ in range(4))
        self.norm = torch.nn.LayerNorm(4)

    def forward(self, input_ids, use_cache):
        x = input_ids
        for layer in self.layers:
            x = layer(x)
        return SimpleNamespace(last_hidden_state=self.norm(x))


def matrices(body):
    return [
        tuple(
            getattr(layer.mlp, n).weight.detach()
            for n in ("gate_proj", "up_proj", "down_proj")
        )
        for layer in body.layers
    ]


class Capacity(unittest.TestCase):
    def test_paired_relative_error(self):
        self.assertEqual(
            report.compare_errors([1] * 32, [4] * 32),
            [32, "+50.00%", "+50.00% to +50.00%"],
        )
        self.assertRaises(ValueError, report.compare_errors, [4] * 32, [1] * 31)

    def test_local_scores_cannot_determine_causal_layout(self):
        panel = {"energy": [1], "cut": [1], "layers": {}, "local": []}
        for j in range(26):
            # Even layers have more improvement but no dependence on partner.
            panel["layers"][str(j)] = [[0], [0]] if j % 2 == 0 else [[0.25], [1]]
            panel["local"].append(1 - j % 2)
        plan = c.design(panel)
        self.assertEqual(plan[c.BEST], list(range(1, 26, 2)))
        self.assertEqual(plan[c.OPPOSITE], plan[c.LOCAL])
        for order in plan.values():
            self.assertEqual(sum(c.widths(order)), 13 * (3584 + 6144))
        self.assertRaises(ValueError, c.widths, list(range(13)))

    def test_exchanges_match_full_physical_interventions(self):
        with torch.random.fork_rng(), torch.no_grad(), patch.object(c, "COUNT", 4):
            torch.manual_seed(7)
            body = Body(5)
            large = Body(8)
            wide, narrow = matrices(large), matrices(body)
            sample = torch.randn(4, 6, 4)
            payload = sample, (torch.arange(4), torch.full((4,), 5))
            ref = c.x.differences(c.x.forward(large, payload))
            old = c.x.forward(body, payload)
            data = c.scan(body, payload, wide, narrow, ref)
            self.assertTrue(torch.equal(old, c.x.forward(body, payload)))
            for j, layer in enumerate(body.layers):
                self.assertEqual(len(layer.mlp._forward_hooks), 0)
                self.assertEqual(layer.mlp.down_proj.in_features, 5)
                c.t.core.assign(layer, wide[j])
                expected = c.x.losses(c.x.forward(body, payload), ref)
                c.t.core.assign(layer, narrow[j])
                self.assertEqual(data["layers"][str(j)][0], expected)
                self.assertNotEqual(data["layers"][str(j)][1], expected)

    def test_allocation_depends_on_both_endpoints(self):
        jobs = list(campaign.plan())
        task = c.job()
        self.assertEqual(jobs.count(task), 1)
        for k in (c.NARROW, c.WIDE):
            self.assertIn(c.t.receipt(k), task.requires)
        self.assertIn(c.runtime.DONE, task.requires)
        for panel in deploy.PANELS:
            trials = list(deploy.jobs(panel))
            self.assertEqual(len(trials), 3)
            for trial in trials:
                self.assertEqual(jobs.count(trial), 1)
                self.assertIn(c.DONE, trial.requires)
                self.assertGreater(jobs.index(trial), jobs.index(task))

    def test_resource_report_rejects_missing_runtime_cost(self):
        incomplete = {"buffers": {"KV": 12, "compute": 30}}
        self.assertRaises(ValueError, deploy.score, incomplete, {"mode": "direct"})
