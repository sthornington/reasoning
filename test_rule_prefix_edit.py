import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rule_prefix_edit as r


class PrefixTests(unittest.TestCase):
    def test_opening_and_matched_positions(self):
        e = SimpleNamespace(tok=SimpleNamespace(pad_token_id=0))
        ps = [[7, 8, 9]] * 96
        streams = {k: [[20, 21, 22, 23, 24] for _ in ps] for k in r.ex.ROLES}
        streams["shield"][1] = [17, 18]
        streams["during"][6] = []
        out = r.batches(ps, streams, e, "cpu")
        for rows in out.values():
            self.assertEqual(len(rows), 24)
            self.assertEqual(rows[0][1][1].tolist(), [2, 3] * 4)
            self.assertEqual(rows[1][1][1].tolist(), [2] * 4)
            self.assertEqual(rows[1][0].tolist(), ps[:4])
            self.assertEqual(
                rows[2][1][0].tolist(), [i for i in range(4) for _ in range(5)]
            )

    def test_intervention_and_rollback(self):
        import torch
        from torch import nn

        with (
            torch.random.fork_rng(devices=[]),
            torch.no_grad(),
            patch.object(r, "SITES", [0, 1]),
            patch.object(r.c, "RANK", 2),
        ):
            torch.manual_seed(54)
            layers = [
                SimpleNamespace(
                    mlp=SimpleNamespace(down_proj=nn.Linear(8, 8, bias=False))
                )
                for _ in range(2)
            ]
            e = SimpleNamespace(
                model=SimpleNamespace(lm_head=nn.Linear(8, 11, bias=False))
            )

            def forward(input_ids, use_cache):
                h = input_ids
                for l in layers:
                    h = h + l.mlp.down_proj(h)
                return SimpleNamespace(last_hidden_state=h)

            b = (
                torch.randn(4, 3, 8) * 0.3,
                (torch.arange(4), torch.ones(4, dtype=torch.long)),
            )
            tasks = [(b, torch.randn(4, 8))]
            weights = [
                (torch.randn(4, 8) * 0.1, torch.randn(8, 4) * 0.1) for _ in layers
            ]
            with (
                patch.object(r.m.base.core, "layers_of", return_value=layers),
                patch.object(r.m.base.core, "backbone_of", return_value=forward),
            ):
                before = r.measure(e, tasks)
                with r.fit.attach(e, r.SITES, weights):
                    scores = r.gradients(e, weights, tasks)
                    values = r.intervene(e, tasks, scores, weights, r.SITES)
                    for i, (direction, prediction) in scores.items():
                        other = -direction
                        _, sizes = r.propose(weights[i], direction, other, i)
                        for size in sizes:
                            self.assertAlmostEqual(size, 1, places=5)
                        self.assertGreater(values[i][-1], 0)
                        # Central difference in activation should agree with projected gradient.
                        delta = 0.01
                        measurements = r.intervene(
                            e, tasks, {i: (direction * delta, 0)}, weights, [i]
                        )
                        self.assertAlmostEqual(
                            measurements[i][-1] / delta, prediction, delta=0.00005
                        )
                self.assertEqual(before, r.measure(e, tasks))

    def test_integrity(self):
        sites = [
            [
                i,
                1 / (i + 1),
                [0.3, -0.3, 0.3] if i < 8 else None,
                [0.1, 0.1, 0] if i < 4 else None,
                [1] * 3 if i < 4 else None,
            ]
            for i in r.SITES
        ]
        data = {
            "sites": sites,
            "files": {k: {"sha256": k, "bytes": 42} for k in r.ARMS},
            "tests": {
                k: {w: [[96, 2, 0.1] for _ in range(12)] for w in r.ex.ROLES}
                for k in (r.PARENT, *r.ARMS)
            },
        }
        r.validate(data, 42)
        self.assertRaises(ValueError, r.validate, data, 43)
        sites[0][4][2] = 1.05
        self.assertRaises(ValueError, r.validate, data, 42)
        sites[0][4][2] = 1.0
        data["tests"][r.PARENT][r.PARENT][1][0] = 92
        self.assertRaises(ValueError, r.validate, data, 42)

    def test_queue(self):
        import rule_anchor_trial as t

        order = list(t.deployments(r, t.PREFIX_RESET))
        self.assertEqual(len(order), 11)
        self.assertTrue(all(r.DONE in j.requires for j in order))
        self.assertEqual(
            {j.marker for j in order[-3:]}, {t.marker(k, "fresh") for k in r.ARMS}
        )
        self.assertIn(t.marker(r.PARENT, "locked"), t.job(r.ARMS[0], "locked").requires)
