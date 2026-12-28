"""Check layer choices, virtual interventions, and deployed file budgets."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import campaign
import capacity_cross as cross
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
    def test_lost_replies_match_by_pair_and_exclude_games(self):
        doc = {
            "rows": [
                {"uid": key, "done": done, "correct": ok}
                for key, done, ok in [
                    ("case-a-1", True, True),
                    ("other-0", True, True),
                    ("case-a-0", False, False),
                    ("other-1", True, True),
                ]
            ],
            "calls": [
                (1, [(34, "limit"), (5, "closed")]),
                (1, [(5, "early"), (40, "limit"), (32, "limit")]),
            ],
        }
        self.assertEqual(report.lost_answers(doc, {"case-a"}), (2, 1, 1, 1))
        with self.assertRaises(ValueError):
            report.lost_answers(doc, {"absent"})
        doc["rows"][2]["uid"] = "case-a-1"
        with self.assertRaises(ValueError):
            report.lost_answers(doc, {"case-a"})

    def test_matched_successes_exclude_teacher_misses(self):
        files = {c.BEST: {1, 2, 9}, c.OPPOSITE: {1, 3, 10}}
        self.assertEqual(
            list(report.turnover({1, 2, 3, 4}, files)),
            [(c.FILES[c.BEST], c.FILES[c.OPPOSITE], 4, 1, 1, 1, 1)],
        )
        self.assertEqual(list(report.turnover({1, 2}, {c.BEST: set()})), [])

    def test_unfitted_groups_partition_the_fixed_layout(self):
        selected = list(range(0, 26, 2))
        wide, narrow = [
            cross.changed(key, selected) for key in (cross.WIDE, cross.NARROW)
        ]
        self.assertEqual(wide, set(selected))
        self.assertEqual(narrow, set(range(1, 26, 2)))
        self.assertFalse(wide & narrow)
        self.assertEqual(wide | narrow, cross.changed(cross.FULL, selected))
        self.assertRaises(ValueError, cross.changed, c.BEST, selected)

    def test_position_controls_only_change_requested_tokens(self):
        with torch.random.fork_rng(), torch.no_grad():
            torch.manual_seed(1234)
            layer = torch.nn.Linear(4, 3, bias=False)
            x = torch.randn(2, 3, 4)
            pos = torch.arange(2), torch.tensor([1, 2])
            selected = torch.zeros(2, 3, dtype=torch.bool)
            selected[pos] = True
            matrix = torch.randn_like(layer.weight)
            old = layer(x)
            last, earlier, every = [
                cross.replace(matrix, pos, mode)(layer, (x,), old)
                for mode in ("last", "earlier", "all")
            ]
            self.assertTrue(torch.equal(old, layer(x)))
            self.assertTrue(torch.equal(last[~selected], old[~selected]))
            self.assertTrue(torch.equal(earlier[selected], old[selected]))
            self.assertTrue(torch.equal(every, torch.nn.functional.linear(x, matrix)))
            torch.testing.assert_close(last + earlier - old, every)
            self.assertRaises(ValueError, cross.replace, matrix, pos, "invalid")

    def test_projection_dependencies(self):
        jobs = list(campaign.plan())
        task = cross.job()
        self.assertEqual(jobs.count(task), 1)
        earlier = [job.marker for job in jobs[: jobs.index(task)]]
        for marker in (c.DONE, c.t.receipt(cross.HI), c.t.receipt(cross.LO)):
            self.assertIn(marker, task.requires)
            self.assertIn(marker, earlier)
        for panel in deploy.PANELS:
            trials = list(deploy.jobs(panel, c.RAW))
            self.assertEqual(len(trials), 3)
            for trial in trials:
                self.assertEqual(jobs.count(trial), 1)
                self.assertIn(cross.DONE, trial.requires)
                self.assertGreater(jobs.index(trial), jobs.index(task))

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
