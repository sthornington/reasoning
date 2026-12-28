"""First-token offsets, gain fits and independent deployment controls."""

import unittest

import torch

import campaign
import capacity_live as c
import evidence_gain as g
import evidence_match_live as live


class FinalNorm(unittest.TestCase):
    def test_bias_fit_on_complete_sets_and_ties(self):
        gaps = [3.0, 5.0, 5.0, 3.0] * 12
        self.assertEqual(g.offset(gaps), -4.0)
        self.assertEqual(g.calls(gaps), [0, 24, 0])
        self.assertEqual(g.calls(gaps, -4), [24, 24, 12])
        self.assertEqual(g.calls(gaps, -5), [24, 0, 0])
        self.assertEqual(g.offset([-2.0, 3.0, 3.0, -2.0] * 12), 0)
        self.assertRaises(ValueError, g.calls, gaps[:-1])

    def test_gain_design_matches_both_token_differences(self):
        gen = torch.Generator().manual_seed(1825)
        h = torch.randn(96, 128, dtype=torch.float64, generator=gen)
        head = torch.randn(3, 128, dtype=torch.float64, generator=gen)
        design, margins = g.features(h, head)
        logits = h @ head.T
        self.assertTrue(torch.allclose(margins, logits[:, 0] - logits[:, 1:].amax(1)))
        change = torch.randn(128, dtype=h.dtype, generator=gen)
        new = h * (1 + change) @ head.T
        idx = logits[:, 1:].argmax(1) + 1
        fixed = (new[:, 0] - new[torch.arange(96), idx]) - margins
        protected = (new[:, 1] - new[:, 2]) - (logits[:, 1] - logits[:, 2])
        self.assertTrue(torch.allclose(design @ change, torch.cat([fixed, protected])))
        self.assertRaises(ValueError, g.fit, h[:48], head)

    def test_bias_control_does_not_have_the_conditional_target(self):
        h = torch.eye(96, dtype=torch.float64)
        head = torch.zeros(3, 96, dtype=torch.float64)
        head[0, :] = 4.0
        out, shift = g.fit(h, head)
        self.assertEqual(set(out), set(g.m.GAIN))
        self.assertTrue(
            all(v.square().mean().sqrt() <= g.LIMIT + 1e-10 for v in out.values())
        )
        self.assertLess(out[g.TARGET][0], out[g.TARGET][1])
        self.assertEqual(out[g.COMMON][0], out[g.COMMON][1])
        self.assertFalse(torch.equal(out[g.TARGET], out[g.SHUFFLED]))
        self.assertTrue(
            torch.equal(out[g.TARGET][72:], torch.zeros_like(out[g.TARGET][72:]))
        )
        self.assertLess(out[g.TARGET][60], 0)
        self.assertEqual(shift, 0.0)

    def test_deliberating_runs_include_all_three_predecessors(self):
        plan = list(campaign.plan())
        earlier = [g.COMMON, g.PARENT, g.e.SOURCE, g.e.b.BASE]
        trials = list(c.jobs("deliberating", earlier))
        for k, trial in zip(earlier, trials, strict=True):
            self.assertEqual(plan.count(trial), 1)
            self.assertLess(plan.index(next(c.jobs("fresh", [k]))), plan.index(trial))
            self.assertGreater(
                plan.index(next(c.jobs("main", [g.COMMON]))), plan.index(trial)
            )

    def test_all_gain_models_get_paired_and_tool_evaluations(self):
        plan = list(campaign.plan())
        start = plan.index(g.job())
        self.assertLess(plan.index(g.w.job()), start)
        for panel in c.PANELS:
            for job in c.jobs(panel, g.m.GAIN):
                self.assertEqual(plan.count(job), 1)
                self.assertIn(g.DONE, job.requires)
                self.assertGreater(plan.index(job), start)
        self.assertEqual(
            set(live.ALL), {*g.w.FREE, *g.m.GAIN, *g.m.ROUTES, *g.m.RECORD, *g.m.RETURN}
        )
