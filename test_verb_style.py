"""Tests for matched prompts, weighted regression and deployment controls."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import campaign
import verb_format_report as detail
import verb_style as m
import verb_style_copies as c


class Style(unittest.TestCase):
    def test_variation_penalty_and_shuffled_alignment(self):
        x = torch.arange(192, dtype=torch.float64).reshape(-1, 1)
        g = x.view(12, 4, 4, 1)
        for mode in ("paired", "shuffled"):
            z = m.reshape(x, mode)
            expected = (
                g
                if mode == "paired"
                else torch.stack([g[:, :, k].roll(-2 * k, 0) for k in range(4)], 2)
            )
            mu = expected.mean(2, keepdim=True)
            torch.testing.assert_close(z.mean(2, keepdim=True), mu)
            torch.testing.assert_close(
                (z - mu).square().sum(), 4 * (expected - mu).square().sum()
            )
            self.assertEqual(sorted(expected.flatten().tolist()), list(range(192)))
            if mode == "shuffled":
                self.assertTrue(((expected - g) % 32 == 0).all())
                self.assertTrue((expected[:, :, 1:] != g[:, :, 1:]).all())
        self.assertRaises(ValueError, m.reshape, x[:-1], "paired")

    def test_ridge_against_primal_system(self):
        rng = torch.Generator().manual_seed(41)
        x = torch.randn(192, 7, generator=rng, dtype=torch.double)
        margin = torch.randn(192, 2, generator=rng, dtype=torch.double)
        updates = m.solve(x, margin)
        y = (
            torch.tensor(m.TARGETS, dtype=torch.double)
            .repeat_interleave(4, 0)
            .repeat(12, 1)
            - margin
        )
        penalty = m.r.RIDGE * x.square().sum(1).mean()
        for mode, w in updates.items():
            a = m.reshape(x, mode).reshape_as(x)
            b = m.reshape(y, mode).reshape_as(y)
            primal = torch.linalg.solve(
                a.T @ a + penalty * torch.eye(7, dtype=x.dtype), a.T @ b
            )
            torch.testing.assert_close(w, primal.T.float())
        self.assertRaises(ValueError, m.solve, x, margin[:, 0])
        margin[0, 0] = float("nan")
        self.assertRaises(ValueError, m.solve, x, margin)

    def test_stability_requires_every_evidence_state_in_each_wording(self):
        with patch.object(m.r, "SELECT", [0, 1]):
            labels = torch.zeros(192, dtype=torch.long)
            x = torch.tensor([[2.0, 0.0, 1.0]]).repeat(192, 1)
            x[0, 0] = 0
            scores, values = m.measure(lambda a: a.clone(), x, labels)
            self.assertEqual(values[:6], [47, 48, 48, 48, 47, 11])
            self.assertEqual(scores[1].tolist(), [1, -1])

    def test_held_out_prediction_and_arguments(self):
        cases = {}
        for i, d in detail.GROUPS:
            for state in detail.v.STATES:
                cases[i, d, state, "first"] = (False, False, 0.0)
                cases[i, d, state, "lesson"] = (False, False, float(i // 2 == 0) * 5.0)
        before, after = detail.preference(cases)[-2:]
        self.assertAlmostEqual(before, 5 / 6)
        self.assertAlmostEqual(after, 10 / 6)
        q = {"name": "Alpha", "others": ["Beta", "Gamma"]}
        words = [
            "FACT Alpha",
            "FACT Alpha extra",
            "alpha",
            "FACT beta",
            "FACT Betamax",
            "FACT Alpha",
        ]
        records = [([m.r.SELECT[0]], (s, 3, i != 5)) for i, s in enumerate(words)]
        keys = [((0, 0, "wrong", "lesson"), q, None)] * len(words)
        args = detail.arguments(keys, {"records": records})
        self.assertEqual(args["lesson", "wrong"], [6, 1, 1, 1, 1, 1, 1])

    def test_copy_comparison_checks_unedited_tokens_and_restoration(self):
        server = SimpleNamespace(metrics=[])
        calls = []

        def fake(model, mode, panels):
            calls.append(mode)
            model.metrics.extend([[3, 1, 0, 7] for _ in range(240)])
            docs = {k: {"rows": []} for k in c.f.t.LABELS}
            return docs, {k: [[(19267, 2)] * 120] for k in docs}

        with patch.object(c.s, "trial", side_effect=fake):
            records = c.f.compare(server, "prior", c.ARMS)
        self.assertEqual(calls, ["08", "38", "48", "18", "08"])
        c.f.check_scores(records, 240, c.ARMS)
        records["4"]["scores"][2][2] = 1.0
        self.assertRaises(ValueError, c.f.check_scores, records, 240, c.ARMS)

    def test_graph(self):
        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(m.job()), 1)
        for method in m.METHODS:
            self.assertEqual(jobs.count(c.a.job(method)), 1)
            for panel in c.f.SIZES:
                task = c.job(method, panel)
                self.assertEqual(jobs.count(task), 1)
                self.assertEqual(task.requires, (c.a.marker(method),))
