"""Check the source and position controls independently on a small CPU network."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import campaign
import capacity_live
import channel_source as m


class FeedForward(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(5, 10, bias=False)
        self.up_proj = torch.nn.Linear(5, 10, bias=False)
        self.down_proj = torch.nn.Linear(10, 5, bias=False)
        self.act_fn = torch.nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.post_attention_layernorm = torch.nn.Identity()
        self.mlp = FeedForward()

    def forward(self, x):
        return x + self.mlp(self.post_attention_layernorm(x))


class Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Layer(), Layer()])

    def forward(self, input_ids, use_cache=False):
        x = input_ids
        for layer in self.layers:
            x = layer(x)
        return x


class Source(unittest.TestCase):
    def test_paired_changes_keep_question_identity_across_all_cuts(self):
        import capacity_report

        groups = {"calculation": {0, 1, 2}, "logic": {3, 4}}
        kept = {
            m.FIXED: {0, 3},
            m.c.LOCAL: {1, 3},
            m.j.JOINT: {0, 1, 2, 4},
            m.STREAM: {1},
        }
        rows, interaction = capacity_report.source_comparisons(groups, kept)
        self.assertEqual(len(rows), 4)
        self.assertIn("| 2 | 2 | 1 | 1 | 1 | 0 |", rows[0])
        self.assertIn("| 1 | 4 | 1 | 3 | 0 | 3 |", rows[1])
        self.assertEqual(interaction[:5], [-1, 2, 0, 3, 3])
        split = list(
            capacity_report.source_skills({"grid": {0, 1, 2}, "logic": {3, 4}}, kept)
        )
        self.assertIn("| Intact | Grid | 3 | 1 | 3 | 1 | 2 | 0 | 2 |", split[0])
        self.assertIn("| Intact | Other skills | 2 | 1 | 1 | 0 | 1 | 1 | 0 |", split[2])

    def test_position_counts(self):
        ids = torch.zeros(136, 40)
        ends = torch.arange(136) % 23 + 16
        points = (
            torch.cat((torch.arange(64), torch.arange(136))),
            torch.cat((ends[:64] - 2, ends)),
        )
        batch = ids, points
        values = m.samples(batch)
        self.assertIs(values[m.FIXED], batch)
        rows, cols = values[m.STREAM][1]
        self.assertEqual(len(rows), 2176)
        self.assertTrue(torch.equal(ends, cols[15::16]))
        self.assertTrue((cols <= ends[rows]).all())
        self.assertRaises(ValueError, m.samples, (ids[:-1], points))

    @torch.no_grad()
    def test_source_and_replay(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(209)
            body = Body()
            x = torch.randn(4, 8, 5)
        engine = SimpleNamespace(model=SimpleNamespace(model=body))
        batch = x, (torch.arange(4), torch.tensor([0, 2, 4, 7]))
        original = m.t.core.remember(engine)
        ref = m.t.capture(engine, batch)[0]
        initial = [list(range(6))] * 2
        cfg = {"active": 10, "decisions": 4, "rotation": [], "limit": 6, "shortlist": 2}

        def packed(gg, mats, ids):
            g, u, w = mats
            return g[ids], u[ids], w[:, ids]

        with (
            patch.object(m.m, "COUNT", 2),
            patch.object(m.j.d.r.pg.b.f, "N", 2),
            patch.object(m.m.f, "PAD", 10),
            patch.object(m.c, "packed", packed),
        ):

            def trial(propagate, full):
                inputs = []

                def choose(x, w, delta, old, **kw):
                    self.assertEqual(delta.count_nonzero().item(), 0)
                    inputs.append(x.clone())
                    return torch.arange(6), {"steps": []}

                with patch.object(m.c, "choose", choose):
                    _, info, states = m.c.fit(
                        engine,
                        None,
                        batch,
                        ref,
                        initial,
                        m.c.LOCAL,
                        cfg,
                        propagate=propagate,
                        full=full,
                    )
                m.equal_states(m.t.capture(engine, batch)[0], ref)
                self.assertTrue(all(z["packed_loss"] > 0 for z in info))
                return inputs, states

            for full in (False, True):
                a, v = trial(False, full)
                b, w = trial(True, full)
                torch.testing.assert_close(a[0], b[0])
                self.assertFalse(torch.equal(a[1], b[1]))
                m.equal_states(v, w)
                self.assertRaises(ValueError, m.equal_states, v, ref)
                intact = m.j.d.r.pg.capture(engine, *batch)
                for i in range(2):
                    torch.testing.assert_close(a[i], intact[i])
            for left, right in zip(original, m.t.core.remember(engine), strict=True):
                self.assertTrue(
                    all(torch.equal(x, y) for x, y in zip(left, right, strict=True))
                )

    def test_scheduled_once(self):
        jobs = list(campaign.plan())
        self.assertEqual(jobs.count(m.job()), 1)
        self.assertEqual(m.job().requires, (m.j.DONE, m.c.DONE))
        for panel in capacity_live.PANELS:
            for job in capacity_live.jobs(panel, m.m.SOURCE_INPUTS):
                self.assertEqual(jobs.count(job), 1)
                self.assertIn(m.DONE, job.requires)
                self.assertLess(jobs.index(m.job()), jobs.index(job))
