"""Validate paired decision gradients, physical choices and rollback."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

import campaign
import capacity_live
import channel_decision as d
from test_channel_source import Body


class Tiny(Body):
    def forward(self, input_ids, use_cache=False):
        return SimpleNamespace(last_hidden_state=super().forward(input_ids, use_cache))


class Decision(unittest.TestCase):
    def test_dual_prompts_have_opposite_targets_and_no_answer_leak(self):
        rows = [([i], [i + 10, 2]) for i in range(60)]
        rows[36:38] = [([36], [91, 70, 2]), ([37], [91, 71, 2])]
        pairs = d.contrasts(rows)
        self.assertEqual(pairs[12:14], [([12], [22, 34]), ([24], [34, 22])])
        self.assertEqual(pairs[36:38], [([36, 91], [70, 71]), ([37, 91], [71, 70])])
        self.assertEqual({q[0] for q, _ in pairs}, set(range(60)))
        rows[1] = [1], rows[0][1]
        self.assertRaises(ValueError, d.contrasts, rows)
        self.assertRaises(ValueError, d.contrasts, rows[:-2])

    @torch.no_grad()
    def test_one_layer_mask_matches_derivative_at_linear_output(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(764)
            body = Tiny().requires_grad_(False)
            head = torch.nn.Linear(5, 4).requires_grad_(False)
            inputs = torch.rand(6, 7, 5), (torch.arange(6), torch.arange(1, 7))
        labels = torch.tensor([[0, 1], [1, 0]] * 3)
        panel = [(inputs, labels)]
        g, original = d.measure(body, head, panel, 10)
        self.assertEqual(g.shape, (2, 3, 10))
        trial = d.mask_trial(body, head, panel, 1, [0, 4, 7], g[1], original)
        observed = torch.tensor(trial["observed"]) - torch.tensor(original)
        torch.testing.assert_close(
            observed.view(3, 2).mean(1), torch.tensor(trial["predicted"])
        )
        # Test an earlier nonlinear layer using a symmetric finite difference.
        values = []
        for step in (-0.01, 0.01):
            gain = torch.ones(6, 10)
            gain[:, 1] += step
            with d.gates(body.layers, {0: gain}):
                values.append(torch.tensor(d.probe(body, head, panel)))
        delta = ((values[1] - values[0]) / 0.02).view(3, 2).mean(1)
        torch.testing.assert_close(delta, g[0, :, 1], atol=1e-5, rtol=1e-4)
        with self.assertRaises(ValueError), d.gates(body.layers, {1: torch.ones(6, 8)}):
            d.probe(body, head, panel)
        self.assertEqual(d.probe(body, head, panel), original)

    def test_reference_objective_after_every_exchange(self):
        gen = torch.Generator().manual_seed(810)
        a, w, g = [
            torch.randn(n, 24, generator=gen, dtype=torch.float64) for n in (30, 10, 8)
        ]
        base = list(range(12))
        ids, stats = d.choose(a, w, g, base, [2, 6], 42, 9, 10)
        mask = torch.arange(24) >= 12
        unit = d.normalize(g, mask, [2, 6])
        self.assertAlmostEqual(unit[:, mask].square().sum().item(), 1)
        signs = torch.tensor(np.random.default_rng(42).choice([-1, 1], size=24))
        baseline = (a[:, mask] @ w[:, mask].T).square().sum()
        for k, v in stats.items():
            h = unit if k == d.MATCH else unit * signs
            torch.testing.assert_close(h.square(), unit.square())
            active = mask.clone()
            score = v["initial"]
            self.assertGreater(len(v["steps"]), 0)
            for i, j, delta in v["steps"]:
                self.assertTrue(active[i] and not active[j])
                active[i], active[j] = False, True
                score += delta
                local = (a[:, active] @ w[:, active].T).square().sum() / baseline
                self.assertAlmostEqual(
                    score, float(local + h[:, active].sum(1).square().sum())
                )
            keep = ids[k].tolist()
            self.assertEqual(keep, torch.where(~active)[0].tolist())
            cfg = {"limit": 9, "active": 24}
            d.verify_layer(v, base, keep, cfg, float(baseline), k == d.MATCH)
            self.assertRaises(
                ValueError,
                d.verify_layer,
                {**v, "fit": v["fit"] + 1},
                base,
                keep,
                cfg,
                float(baseline),
                k == d.MATCH,
            )
        self.assertRaises(ValueError, d.normalize, g * 0, mask, [2, 6])

    def test_reversals_and_directional_errors_have_separate_scores(self):
        parent = [1.0, 1.0] * 30
        edited = [-1.0, 3.0] + parent[2:]
        observed = list(d.summary(parent, edited, [0.0] * 30))
        self.assertEqual(observed[0], ("Verdict", 6, 0, 0, 6, 5, 0, 1))
        data = {
            "reference": parent,
            "packed": dict.fromkeys(d.ARMS, edited),
            "causal": {
                k: {
                    str(i): {"predicted": [0.0] * 30, "observed": edited}
                    for i in d.SITES
                }
                for k in d.ARMS
            },
        }
        d.validate_readout(data)
        data["causal"][d.MATCH]["4"]["predicted"][-1] = float("nan")
        self.assertRaises(ValueError, d.validate_readout, data)

    def test_dispatched_once_and_all_arms_checked(self):
        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(d.job()), 1)
        self.assertIn(d.j.DONE, d.job().requires)
        self.assertIn(d.lessons.DONE, d.job().requires)
        for panel in capacity_live.PANELS:
            for job in capacity_live.jobs(panel, d.m.DECISION):
                self.assertEqual(jobs.count(job), 1)
                self.assertIn(d.DONE, job.requires)
                self.assertLess(jobs.index(d.job()), jobs.index(job))
