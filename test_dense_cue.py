from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import dense_cue_map as m


class CueTests(TestCase):
    def test_mixed_or_already_present(self):
        import torch

        a = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]])
        b = torch.tensor([[1.0], [1.0], [-1.0], [-1.0]])
        x, y = m.separate(a, b)
        torch.testing.assert_close(x, a * b)
        self.assertTrue(y.eq(0).all())
        x, y = m.separate(2 * torch.ones_like(a), a * b)
        torch.testing.assert_close(y, 2 * a * b)
        self.assertTrue(x.eq(0).all())
        with self.assertRaises(ValueError):
            m.parts(x[:-1])

    def test_decomposition_and_order(self):
        import torch

        rng = torch.Generator().manual_seed(176)
        g, u = torch.randn(2, 32, 17, generator=rng)
        x, y = m.separate(g, u)
        torch.testing.assert_close((x + y)[::4], m.parts(g * u)[3])
        ix = torch.arange(len(g)) ^ 1
        a, b = m.separate(g[ix], u[ix])
        torch.testing.assert_close(a, x[ix])
        torch.testing.assert_close(b, y[ix])

    def test_swap_slots_and_ties(self):
        n = m.N
        choices = [(list(range(23, 33)), [])] * n
        choices[0] = (list(range(25, 33)), [1, 4, 9, 11])
        scores = {k: [[0.0] * 33 for i in range(n)] for k in (m.MIX, m.CARRIED)}
        scores[m.MIX][0][9] = 2
        scores[m.CARRIED][0][11] = 4
        plan = m.sort(scores, choices)
        self.assertEqual(plan[m.MIX][0], [9, 1])
        self.assertEqual(plan[m.OPPOSITE][0], [4, 11])
        self.assertEqual(plan[m.CARRIED][0], [11, 1])
        scores[m.CARRIED][0][8] = float("nan")
        with self.assertRaises(ValueError):
            m.sort(scores, choices)

    def test_preactivation_measurement_and_rollback(self):
        import torch
        from torch import nn

        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = nn.Linear(7, 512, bias=False)
                self.up_proj = nn.Linear(7, 512, bias=False)
                self.down_proj = nn.Linear(512, 7, bias=False)
                self.act_fn = nn.SiLU()

            def forward(self, x):
                return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        layers = [SimpleNamespace(mlp=MLP().requires_grad_(False)) for _ in range(2)]

        def forward(engine, batch):
            x, (a, b, _) = batch
            for layer in layers:
                x = x + layer.mlp(x)
            return x[a, b]

        batch = (
            torch.randn(16, 2, 7),
            (torch.arange(16), torch.ones(16, dtype=torch.long), torch.arange(16) % 2),
        )
        with (
            patch.multiple(m, N=2, H=512, B=2, YES=0, NO=1),
            patch.object(m.q.core, "layers_of", return_value=layers),
            patch.object(m.q, "forward", forward),
        ):
            ref = forward(None, batch)
            base, grad = m.measure(None, batch, True)
            _, captures = m.measure(None, batch, False)
            self.assertTrue(torch.equal(base, ref))
            self.assertEqual(tuple(grad[m.MIX].shape), (2, 2))
            changes = {1: captures[0][1]}
            new = m.remove(None, batch, changes)
            expected = m.margin(ref, batch[1][2]) - m.margin(new, batch[1][2])
            torch.testing.assert_close(
                expected.mean(), grad[m.MIX][1].sum(), atol=1e-6, rtol=1e-5
            )
            self.assertTrue(torch.equal(forward(None, batch), ref))

    def test_disputed_groups_and_byte_identity(self):
        import numpy as np

        import dense_cue_cut as cut

        available = [list(range(23)), [*range(20), 23, 24, 25]]
        a, b = [np.array(x, dtype=np.uint8).reshape(23, 1) for x in available]
        chosen = [20, 23, 25]
        data = cut.blocks(a, b, available, chosen)
        self.assertEqual(data.ravel().tolist(), [*range(20), 20, 23, 25])
        for wrong in ([20, 23, 23], [20, 23, 26], [0, 21, 22], [21]):
            with self.assertRaises(ValueError):
                cut.blocks(a, b, available, wrong)
        b[0] = 19
        with self.assertRaises(ValueError):
            cut.blocks(a, b, available, chosen)

    def test_registration_and_assembled_inputs(self):
        import dense_cue_cut as cut
        from route_revision import report_identifiers

        if not m.cases.SEAL.exists() or not m.p.DONE.exists():
            self.skipTest("Private panels unavailable")
        with report_identifiers():
            tasks = m.panels()
            self.assertEqual([len(v) for v in tasks.values()], [128, 128, 192])
            for rows in tasks.values():
                for i in range(0, len(rows), 4):
                    yes = [r.yes for r in rows[i : i + 4]]
                    self.assertEqual(yes, [yes[0], not yes[0], not yes[0], yes[0]])
            layout = cut.retained()
            self.assertEqual(sum(len(set(a) & set(b)) for a, b in layout), 549)
            if m.DONE.exists():
                plans = m.records()["plan"]["retain"]
                kept = {
                    name: [
                        cut.plan(ids, selection)
                        for ids, selection in zip(layout, rows, strict=True)
                    ]
                    for name, rows in plans.items()
                }
                self.assertEqual(
                    sum(
                        len(set(a) ^ set(b))
                        for a, b in zip(kept[m.MIX], kept[m.OPPOSITE], strict=True)
                    ),
                    98,
                )

    def test_require_reference_and_exact_replays(self):
        import dense_cue_trial as t

        self.assertIn(m.DONE, t.cut.job().requires)
        for mode in (t.v.TOOLS, t.v.THINK):
            jobs = list(t.study.jobs(mode))
            self.assertEqual([j.command[-2] for j in jobs], [*m.SORTS, t.RESTORE])
            for idx, j in enumerate(jobs):
                self.assertIn(t.cut.DONE, j.requires)
                for k, arm in t.cut.CONTROL:
                    self.assertIn(t.prior.marker(k, arm, mode), j.requires)
                if idx:
                    self.assertIn(jobs[idx - 1].marker, j.requires)
                if mode == t.v.THINK:
                    self.assertIn(
                        t.study.marker(t.REF, t.RESTORE, t.v.TOOLS), j.requires
                    )

    def test_output_precision_uses_same_representation(self):
        import torch

        import dense_cue_precision as arithmetic

        h = torch.tensor([[1.0, 1.0], [1.0, 0.0]], dtype=torch.bfloat16)
        w = torch.tensor([[256.0, 0.5], [256.0, 0.0]], dtype=h.dtype)
        scores = arithmetic.head_scores(h, w, torch.tensor([m.NO, m.YES]))
        self.assertEqual(scores, [-0.5, 0.0])
        self.assertEqual(float((h @ w.T)[0].diff().item()), 0.0)
        with self.assertRaises(ValueError):
            arithmetic.head_scores(h, w[:1], torch.tensor([m.NO, m.YES]))
