"""Causal controls for deciding whether an observation matches a card."""

import unittest
from types import SimpleNamespace

import torch

import campaign
import evidence_match as e
import evidence_match_report as report
from test_capacity_mix import Body


class Match(unittest.TestCase):
    def test_only_the_interaction_changes_the_score(self):
        bias = torch.tensor([5.0, 6.0, 9.0, 10.0])
        effects = torch.tensor([-1.0, 1.0, 1.0, -1.0])
        self.assertEqual(e.contrast(bias).item(), 0)
        self.assertEqual(e.contrast(bias + 2 * effects).item(), 2)
        z = torch.tensor([[1.0, 2.0, 3.0], [2.0, 1.0, 3.0]])
        self.assertTrue(torch.allclose(e.gap(z), e.gap(z + 6)))
        self.assertTrue(torch.equal(e.gap(z), e.gap(z[:, [0, 2, 1]])))

    def test_exchanges_only_final_positions_within_a_quartet(self):
        y = torch.arange(8 * 3 * 2).reshape(8, 3, 2)
        pos = torch.arange(8), torch.arange(8) % 3
        for kind, indices in (
            ("name", [2, 3, 0, 1]),
            ("record", [1, 0, 3, 2]),
            ("both", [3, 2, 1, 0]),
        ):
            z = e.exchange(pos, kind)(None, None, y)
            self.assertTrue(
                torch.equal(z[pos], y[pos][indices + [j + 4 for j in indices]])
            )
            z[pos] = y[pos]
            self.assertTrue(torch.equal(y, z))

    def test_require_both_effects_for_selection(self):
        values = [(9, 0), (4, 3), (1, -1), (-6, -5), (2, 2), (1, 0)]
        scan = {
            "layers": {
                str(i): {"both": [10], "name": [10 - a], "record": [10 - b]}
                for i, (a, b) in enumerate(values)
            }
        }
        self.assertEqual(
            e.select(scan, [(0, 3), (3, 6)]), {"selected": [1, 4], "quiet": [2, 5]}
        )

    def test_scan_removes_hooks_and_replays_the_full_model(self):
        with torch.no_grad(), torch.random.fork_rng():
            torch.manual_seed(153)
            body = Body(6)
            engine = SimpleNamespace(
                model=SimpleNamespace(
                    model=body, lm_head=torch.nn.Linear(4, e.YES + 1, bias=False)
                )
            )
            inputs = torch.randn(8, 3, 4), (torch.arange(8), torch.arange(8) % 3)
            before = e.x.forward(body, inputs)
            out = e.scan(engine, inputs, [1, 3])
            self.assertEqual(len(out["layers"]["1"]["name"]), 2)
            self.assertEqual(e.measure(engine, before), out["baseline"])
            self.assertTrue(torch.equal(before, e.x.forward(body, inputs)))
            self.assertFalse(any(layer.mlp._forward_hooks for layer in body.layers))

    def test_mapped_before_refits(self):
        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(e.job()), 1)
        for req in e.job().requires:
            self.assertTrue(any(j.marker == req for j in jobs[: jobs.index(e.job())]))

    def test_report_tracks_separate_interventions_and_retains_sign(self):
        data = {"sites": {"selected": [0, 2], "quiet": [1, 3]}}
        for key, sign in (("fit", 1), ("check", -1)):
            data[key] = {
                "layers": {
                    str(i): {
                        "both": [0, 2],
                        "name": [sign * i, sign * i + 2],
                        "record": [0, 0],
                    }
                    for i in range(4)
                }
            }
        rows = report.exchanges(data)
        self.assertEqual(
            rows[2], "| Selected | Mean | -1.0000 | +1.0000 | +1.0000 | +1.0000 |"
        )
        self.assertEqual(
            rows[5], "| Quiet | Mean | -2.0000 | +1.0000 | +2.0000 | +1.0000 |"
        )
        self.assertTrue(all(r.count("|") == 7 for r in rows))
