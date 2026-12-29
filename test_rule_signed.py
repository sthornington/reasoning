"""Guard the signed coefficient, untouched clues and independent confirmation."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import campaign
import rule_confirm as c
import rule_signed as g
import rule_structure_report as report


class Signed(unittest.TestCase):
    def test_mirrored_interventions_have_the_same_clues_and_outputs(self):
        gen = torch.Generator().manual_seed(106)

        def features(h, w):
            return torch.randn(h, w, generator=gen)

        coeff = features(14, 10)
        other = g.directions(coeff)
        minus, plus = other[g.MINUS], other[g.PLUS]
        torch.testing.assert_close(plus[0] - coeff[0], coeff[0] - minus[0])
        cols = features(10, 12)
        weights = features(10, 24)
        a, b = [g.g.product(v[0], v[2:], cols, weights) for v in (minus, plus)]
        self.assertTrue(torch.equal(a[1], b[1]) and torch.equal(a[2], b[2]))
        self.assertTrue(torch.equal(a[0][0], coeff[0] - coeff[1]))
        self.assertTrue(torch.equal(b[0][-1], -(coeff[0] + coeff[1])))
        self.assertRaises(ValueError, g.directions, coeff[1:])

    def test_recover_signed_activations_and_remove_hook(self):
        gate = torch.nn.Identity()
        layer = SimpleNamespace(mlp=SimpleNamespace(gate_proj=gate))
        body = SimpleNamespace(layers={g.p.LAYER: layer})
        x = torch.tensor([[[2.0, 3.0, -2.0, -3.0]], [[-1.0, -3.0, 1.0, 3.0]]])
        inputs = x, (torch.arange(2), torch.zeros(2, dtype=torch.long))
        with patch.object(g.s.x, "forward", side_effect=lambda _, v: gate(v[0])):
            self.assertEqual(g.responses(body, inputs, [0, 1, 2, 3]), [2.5, -2.0])
        self.assertFalse(gate._forward_hooks)

    def test_signed_diagnostic_requires_both_directions(self):
        scores = {"Base": [1.0] * 96, "Reverse clues": {"Clues": [-1.0, 2.0] * 48}}
        self.assertEqual(g.diagnostics(scores), (2.0, -1.0, 0, 12))
        scores["Reverse clues"]["Clues"][0:8] = [0.0] * 8
        self.assertEqual(g.diagnostics(scores)[2:], (1, 12))

    def test_unseen_groups_and_balanced_names(self):
        def groups(qs):
            return {
                frozenset(g.f.names.roles(q.prompt)) for q in qs if q.domain == "logic"
            }

        excluded = groups(c.s.questions()) | groups(c.w.questions())
        for qs in c.r.validate_cases().values():
            excluded.update(groups(qs))
        qs = c.questions()
        self.assertEqual(len(groups(qs) - excluded), 12)
        self.assertEqual(len(qs), 144)
        rows = [
            {"uid": q.uid, "pred": q.answer, "done": True, "correct": True} for q in qs
        ]
        self.assertEqual(
            report.totals(report.analyze(rows, c), None)[::3][:3], [144, 72, 36]
        )
        self.assertRaises(ValueError, c.verified, {"direct": [], "deliberating": []})
        self.assertRaises(ValueError, c.job, "teacher", 24)

    def test_plan_freezes_files_before_confirmation(self):
        jobs = list(campaign.plan())
        self.assertEqual(len(jobs), len({j.marker for j in jobs}))
        self.assertEqual(jobs.count(g.job()), 1)
        self.assertIn(g.swaps.DONE, g.job().requires)
        self.assertIn(g.DONE, c.prepare().requires)
        teacher = c.job("teacher", 768)
        self.assertEqual(teacher.command[0], "./vllm-run")
        self.assertIn(c.INPUTS, teacher.requires)
        for k in g.FILES:
            self.assertEqual(g.t.receipt(k), g.DONE)
            self.assertIn(g.DONE, c.s.direct.job(k).requires)
            items = [
                g.job(),
                c.s.direct.job(k),
                c.s.job(k, 24),
                c.w.job(k, 24),
                c.prepare(),
                c.job(k, 24),
                teacher,
                c.job(k, 768),
            ]
            indices = [jobs.index(x) for x in items]
            self.assertEqual(indices, sorted(indices))
            self.assertIn(teacher.marker, c.job(k, 768).requires)
            self.assertIn(c.INPUTS, c.job(k, 24).requires)
            self.assertNotIn(c.INPUTS, g.job().requires)
            self.assertEqual(c.job(k, 24).command[-3:], ("rule_confirm.py", k, "24"))
