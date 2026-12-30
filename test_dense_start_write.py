import copy
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import dense_start_trial as r
import dense_start_write as w


class Start(unittest.TestCase):
    def test_scales_and_intersections(self):
        self.assertEqual(w.pick([0, 91, 96, 92]), 1)
        self.assertEqual(w.pick([0, 14, 14, 11]), 1)
        self.assertEqual(w.pick([0, 1, 2, 3]), 4)
        for values in ([0, 1], [97, 12, 13, 14], [-1, 12, 23, 96]):
            with self.assertRaises(ValueError):
                w.pick(values)
        self.assertEqual(
            w.summary([[2, 3], [4, 2], [5, 1]], [[1, 2], [2, 5], [1, 2]], 2),
            [1, 1, 1, 1, 3, 1],
        )
        with self.assertRaises(ValueError):
            w.summary([[2, 3]], [], 2)

    def test_missing_changes(self):
        records = {
            k: {
                arm: {mode: [2, 4, 3, 1, 5, 0.2] for mode in w.conditions(k)}
                for arm in w.ARMS
            }
            for k in w.SPLITS
        }
        w.check_rows(records)
        for bad in (
            [2, 4, 2, 1, 3, 0.0],
            [2, 4, 3, 1, 3, 1.0],
            [1, 4, 3, 0, 3, 0.1],
            [2, 4, 3, 1, 5, float("nan")],
        ):
            b = copy.deepcopy(records)
            b["rules"][w.PLAIN][w.f.LAST] = bad
            with self.assertRaises(ValueError):
                w.check_rows(b)
        del records["rules"][w.PLAIN][w.f.PAST]
        with self.assertRaises(ValueError):
            w.check_rows(records)

    def test_joint_system(self):
        import torch

        gen = torch.Generator().manual_seed(412)

        def rand(*args):
            return torch.randn(*args, generator=gen, dtype=torch.double)

        x = [rand(8, 9), rand(8, 4)]
        g = [rand(8, 3), rand(8, 3)]
        d = rand(8)
        j = torch.cat(
            [
                torch.einsum("nr,ni->nri", v, u).flatten(1)
                for v, u in zip(g, x, strict=True)
            ],
            1,
        )
        lam = 0.01 * j.square().sum() / 8
        test = torch.cat([a.flatten() for a in w.solve(x, g, d)])
        expected = torch.linalg.solve(
            j.T @ j + lam * torch.eye(j.size(1), dtype=j.dtype), j.T @ d
        )
        torch.testing.assert_close(test, expected)
        with self.assertRaises(ValueError):
            w.solve(x, [torch.zeros_like(a) for a in g], d)

    def test_protection_and_effective_norm(self):
        import torch

        params = [
            (torch.zeros(2, 3), torch.tensor([[3.0, 1.0], [1.0, 1.0], [0.0, -1.0]]))
        ]
        keys = [torch.tensor([[1.0, 3.0, 0.0], [1.0, 0.0, 2.0]])]
        guards = [torch.tensor([[1.0, 0.0, 0.0]])]
        deriv = [torch.tensor([[3.0, 1.0, 2.0], [1.0, 2.0, 4.0]])]
        scores = torch.tensor([-1.0, 0.0])
        a = w.matched(params, keys, deriv, guards, scores)
        new = [w.update(params, a[arm], 1.0) for arm in w.ARMS]
        u, v = [w.norm(params, p)[0] for p in new]
        self.assertAlmostEqual(u, v, places=5)
        self.assertLess(a[w.PROTECT][0][:, 0].norm(), 0.01 * a[w.PLAIN][0][:, 0].norm())
        # An invertible change of factor coordinates must leave the effective edit invariant.
        b = params[0][1]
        params2 = [(params[0][0], b @ torch.tensor([[2.0, 1.0], [0.0, 1.0]]))]
        a2 = w.matched(params2, keys, deriv, guards, scores)
        for arm in w.ARMS:
            torch.testing.assert_close(b @ a[arm][0], params2[0][1] @ a2[arm][0])
        with self.assertRaises(ValueError):
            w.norm(params, params2)

    def test_last_position_gradients_and_replay(self):
        import torch

        gen = torch.Generator().manual_seed(482)

        def rand(*args):
            return torch.randn(*args, generator=gen) * 0.2

        layers = [
            NS(
                mlp=NS(
                    down_proj=torch.nn.Linear(5, 5, bias=False).requires_grad_(False)
                )
            )
            for _ in range(2)
        ]
        for layer in layers:
            layer.mlp.down_proj.weight.copy_(rand(5, 5))

        def model(engine, batch):
            h, (rows, cols, _) = batch
            for layer in layers:
                h = h + layer.mlp.down_proj(h.cumsum(1))
            return h[rows, cols]

        weights = [(rand(2, 5), rand(5, 2)) for _ in layers]
        batch = (rand(3, 4, 5), (torch.arange(3), torch.tensor([3, 1, 2]), None))
        data = [batch]
        with (
            patch.object(w.f, "SITES", (0, 1)),
            patch.object(w.q.core, "layers_of", return_value=layers),
            patch.object(w.q, "forward", side_effect=model),
            patch.object(w.f, "batches", side_effect=lambda e, groups: groups),
            torch.no_grad(),
        ):
            base = w.predict(None, weights, data, 0)
            edits = w.directions(None, weights, data, [(batch[0] * 0.7, batch[1])], 0)
            edited = w.update(weights, edits[w.PROTECT], 0.1)
            edited_logits = w.predict(None, edited, data, 0)
            self.assertEqual(
                edited_logits, w.predict(None, weights, data, 0, edited, w.f.BOTH)
            )
            self.assertNotEqual(edited_logits, base)
            self.assertNotEqual(
                w.predict(None, weights, data, 0, edited, w.f.LAST),
                w.predict(None, weights, data, 0, edited, w.f.PAST),
            )
            self.assertEqual(base, w.predict(None, weights, data, 0))

    def test_measurement_and_generation(self):
        trial = {arm: {k: [1, 2, 3] for k in w.SPLITS} for arm in r.PARENTS}
        trial[w.PROTECT]["rules"] = [1, 1, 4]
        self.assertEqual(r.metrics(trial, 1)["rules"][w.PROTECT], [1, 2, 2])
        with patch.object(r.old, "check_orders", return_value=[True, True, False]):
            records = {r.ref.b.CHANGED: {"divergence": [0, 2, 0]}}
            self.assertEqual(r.outcomes(r.REPEAT, records, {}), [True, False, False])
        jobs = [w.job(), *r.jobs()]
        self.assertEqual(len({j.marker for j in jobs}), 6)
        self.assertIn(w.DONE, jobs[1].requires)
        for job in jobs[2:]:
            self.assertIn(r.FIRST, job.requires)
            self.assertIn(
                w.g.TEACHER if "rules" in job.key else w.t.TEACHER, job.requires
            )

    def test_breakdowns_and_tables(self):
        import dense_start_report as s

        record = {
            k: {
                arm: {mode: [2, 4, 3, 1, 5, 0.2] for mode in w.conditions(k)}
                for arm in w.ARMS
            }
            for k in w.SPLITS
        }
        start = {k: {a: [2, 4, 5] for a in w.ARMS} for k in w.SPLITS}
        plan = {
            "files": {a: {"fit": 90, "norms": [0.3, 0.4]} for a in w.ARMS},
            "grid": [0, 12, 90, 96],
            "original": 0,
            "scale": 2,
        }
        sections = s.fitting(plan) + s.tables(record) + s.first(start)
        for block in "\n".join(sections).split("\n\n"):
            if block.startswith("|"):
                self.assertEqual(len({x.count("|") for x in block.splitlines()}), 1)
        self.assertIn("0.50000", "\n".join(sections))
        base = {10, 11, 12}
        new = {11, 12, 13, 14, 15}
        self.assertEqual(
            s.d.rules.overlap(set(range(10, 15)), base, new), [5, 5, 4, 1, 2, 1]
        )
        self.assertEqual(
            s.stable(r.REPEAT, [True, True], {r.ref.b.CHANGED: {"divergence": [2, 0]}}),
            [False, True],
        )
