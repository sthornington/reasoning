"""Verify frozen block selection and causal interpolation at the unedited model."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import compact_map as cm
from compact_transfer import RESTORE, jobs
from width_study import SEEDS


class Discovery(unittest.TestCase):
    def test_predeclared_sites_and_replay(self):
        widths = [5120] * 20 + [8352] * 6
        x = [[[i - 10, 0.0] for i in range(cm.DEPTH)] for _ in range(12)]
        scores = cm.predictions(x)
        arms = cm.select(scores, widths)
        self.assertEqual(arms["same"], [19, 18, 17, 16])
        self.assertEqual(arms["wide"], [25])
        self.assertEqual(arms["sameweak"], [10, 11, 9, 12])
        self.assertEqual(len({i for sites in arms.values() for i in sites}), 15)
        self.assertEqual(arms, cm.select(scores, widths))
        with self.assertRaises(ValueError):
            cm.select(scores[:-1] + [float("nan")], widths)
        with self.assertRaises(ValueError):
            cm.predictions(x[:-1])

        panel = [[0.0] * 4 for _ in range(24)]
        data = {
            "meta": {"widths": widths},
            "arms": arms,
            "gradient": x,
            "baseline": panel,
            "reference": panel,
            "groups": {k: {"change": panel, "reverse": panel} for k in arms},
            "blocks": [panel] * 26,
        }
        other = {**data, "gradient": [list(reversed(r)) for r in x]}
        with (
            patch.object(
                cm,
                "read",
                side_effect=lambda p: data if p.parent.name == str(SEEDS[0]) else other,
            ),
            patch.object(cm, "meta", return_value=data["meta"]),
        ):
            self.assertEqual(cm.checked_map(SEEDS[1])["arms"], arms)
            other["arms"] = cm.select(cm.predictions(other["gradient"]), widths)
            with self.assertRaises(ValueError):
                cm.checked_map(SEEDS[1])
            data["reference"] = panel[:23]
            with self.assertRaises(ValueError):
                cm.checked_map(SEEDS[0])

    def test_gradient_and_exception_rollback(self):
        import torch

        def layer(multiplier):
            mlp = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
            mlp.requires_grad_(False).weight.fill_(multiplier)
            return SimpleNamespace(mlp=mlp)

        left, right = [layer(2), layer(3)], [layer(4), layer(5)]

        def f():
            x = torch.arange(1, 7, dtype=torch.float64).reshape(2, 3, 1)
            return left[1].mlp(left[0].mlp(x)).sum()

        g = torch.zeros(2, 2, 2, dtype=torch.float64, requires_grad=True)
        last = torch.tensor([1, 2])
        original = f().item()
        with (
            self.assertRaisesRegex(RuntimeError, "injected"),
            cm.interpolate(left, right, g, last),
        ):
            y = f()
            self.assertEqual(y.item(), original)
            (derivative,) = torch.autograd.grad(y, g)
            for i, group in enumerate(left):
                for row in range(2):
                    for phase in range(2):
                        with torch.no_grad():
                            g[i, row, phase] = 1.0
                            self.assertAlmostEqual(
                                f().item() - original,
                                derivative[i, row, phase].item(),
                            )
                            g.zero_()
            self.assertEqual(derivative[0, 0].tolist(), [24, 12])
            raise RuntimeError("injected")
        self.assertTrue(all(not x.mlp._forward_hooks for x in left))
        self.assertEqual(f().item(), original)

    def test_map_precedes_exports(self):
        from campaign import plan
        from compact_transfer import model
        from thinking_tools import job as tools

        planned = list(plan())
        for seed in SEEDS:
            probe = cm.job(seed)
            self.assertIn(probe, planned)
            for arm in RESTORE:
                build = next(jobs(seed, [arm]))
                self.assertIn(probe.marker, build.requires)
                self.assertLess(planned.index(probe), planned.index(build))
                self.assertIn(tools(model(seed, arm)), planned)

    def test_reloaded_scores(self):
        import torch

        d = {
            "baseline": [[-1.0, -1.0]],
            "groups": {"mapped": {"change": [[0.125, -0.5]]}},
        }
        engine = SimpleNamespace(tok=None)
        scores = torch.tensor([[-0.875, -1.5]])
        with (
            patch.object(cm, "batches", return_value=None),
            patch.object(cm, "measure", return_value=scores),
            patch.object(cm, "checked_map", return_value=d),
        ):
            cm.replay(engine, SEEDS[0], "mapped")
            scores[0, 0] += 0.0001
            with self.assertRaisesRegex(RuntimeError, "reproduce"):
                cm.replay(engine, SEEDS[0], "mapped")

    def test_missing_evidence_errors(self):
        from compact_report import action_errors
        from evidence_policy import cases

        qs = [x for x in cases("test") if x.role in ("seek", "spent")][:8]
        preds = ["U", "F wrong", "A 120", "F wrong", "?", "U", qs[6].gold, "U"]
        rows = [
            {"uid": q.uid, "done": True, "text": s}
            for q, s in zip(qs, preds, strict=True)
        ]
        rows[5]["done"] = False
        self.assertEqual(action_errors(qs, rows), [1, 1, 1, 1, 2, 2])
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            action_errors(qs, rows[::-1])
