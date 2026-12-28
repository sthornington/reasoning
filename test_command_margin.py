"""Check the multi-position Jacobian, original margins and physical dependencies."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import command_margin as cm


class CommandMargin(unittest.TestCase):
    def test_same_totals_can_hide_opposite_changes(self):
        from command_margin_report import overlap

        # 0 survives, 1 is lost twice, 2 is new twice, 3 and 4 change in opposite directions.
        a, b = {0, 1, 3}, {0, 1, 4}
        x, y = {0, 2, 4}, {0, 2, 3}
        self.assertEqual(overlap(a, b, x, y), [2, 2, 1, 2, 2, 1, 1, 2])
        self.assertEqual(overlap(a, b, a, b), [2, 2, 2, 0, 0, 0, 0, 0])
        self.assertEqual(overlap(a, b, a | b, a | b), [2, 4, 2, 1, 1, 0, 0, 0])

    def test_rivals_and_reference(self):
        sample = torch.tensor(
            [[3.0, 2.0, 1.0], [0.0, 2.0, 3.0], [2.0, 1.0, 0.0], [4.0, 1.0, 3.0]]
        )
        y = torch.tensor([0, 0, 2, 2])
        active = cm.opening([(1, None), (2, None), (1, None)], y)
        self.assertEqual(active.tolist(), [True, True, False, True])
        self.assertRaises(ValueError, cm.opening, [(2, None)], y)
        old, shift, ref = cm.margins(sample, y, active)
        self.assertEqual(old.tolist(), [1.0, -3.0, 1.0, -1.0])
        self.assertEqual(shift.tolist(), [0.0, 2.0, 0.0, 2.0])
        changed = sample.clone()
        changed[2, :] = torch.tensor([0.0, 1.0, 6.0])
        changed[3, :] = torch.tensor([1.0, 5.0, 4.5])
        gap, move, _ = cm.margins(changed, y, active, ref)
        self.assertEqual(gap.tolist(), [1.0, -3.0, -1.0, -0.5])
        self.assertEqual(move.tolist(), [0.0, 2.0, 2.0, 1.5])

    def test_last_layer_jacobian_on_successive_tokens(self):
        rng = torch.Generator().manual_seed(834)
        layer = torch.nn.Linear(512, 4, bias=False)
        layer.requires_grad_(False)
        x = torch.randn(2, 5, 512, generator=rng)
        loc = (torch.tensor([0, 0, 0, 1]), torch.tensor([1, 2, 3, 1]))
        labels = torch.tensor([1, 2, 3, 0])
        train = torch.tensor([True, False, True, False])
        original = layer.weight.clone()
        layer.weight.mul_(1.2)
        modules = [SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))] * 26

        def logits(_, batch):
            return layer(x)[loc]

        with (
            patch.object(cm.t.core, "layers_of", return_value=modules),
            patch.object(cm.s.writer, "logits", logits),
            torch.no_grad(),
        ):
            j, request, ref = cm.linearize(
                None, (x, loc), labels, train, original, None
            )
            with self.assertRaisesRegex(ValueError, "Repeated prefix"):
                cm.linearize(
                    None,
                    (x, (loc[0], torch.ones(4, dtype=torch.long))),
                    labels,
                    train,
                    original,
                    None,
                )
        self.assertFalse(layer._forward_hooks)

        def forward(z):
            w = original * z.repeat_interleave(256, dim=1)
            pred = torch.nn.functional.linear(x[loc], w)
            return cm.margins(pred, labels, train, ref)[0]

        exact = torch.autograd.functional.jacobian(forward, torch.full((4, 2), 1.2))
        torch.testing.assert_close(j, exact.flatten(1), atol=1e-5, rtol=1e-5)
        self.assertEqual(request[~train].abs().sum().item(), 0.0)

    def test_solve_about_original(self):
        a = torch.eye(4)
        prev = torch.tensor([0.2, -0.1, 0.3, 0.0])
        y = torch.tensor([0.0, 0.1, 2.0, -2.0])
        expected = torch.lerp(prev, (y + prev) / (1 + cm.s.RIDGE), cm.STEP).clamp(
            -0.5, 0.5
        )
        torch.testing.assert_close(cm.adjust(a, y, prev), expected)
        self.assertRaises(ValueError, cm.adjust, a[:2], y, prev)
        self.assertRaises(ValueError, cm.adjust, a * 0, y, prev)
        self.assertRaises(ValueError, cm.adjust, a, y * float("nan"), prev)

    def test_order(self):
        import campaign
        import evidence_live as live

        plan = list(campaign.plan())
        ix = {j.key: i for i, j in enumerate(plan)}
        self.assertEqual(len(ix), len(plan))
        self.assertEqual(len(set(live.FILES)), len(live.FILES))
        for g, base in cm.SOURCES.items():
            job = cm.job(g)
            self.assertIn(cm.t.receipt(base), job.requires)
            self.assertIn(base, live.FILES)
            for key in cm.keys(g):
                self.assertEqual(cm.owner(key), g)
                self.assertEqual(cm.t.receipt(key), job.marker)
                self.assertEqual(cm.t.role(key)[0], cm.t.role(base)[0])
                for prefix in (
                    "state-tool-direct-",
                    "independent-direct-",
                    "evidence-live-direct-",
                    "evidence-live-deliberating-",
                    "layer-reserve-",
                    "independent-deliberating-",
                    "work-repeat-",
                ):
                    self.assertLess(ix[job.key], ix[prefix + key])

    def test_report_requires_complete_commands(self):
        from command_margin_report import commands

        acts = [[0.1, 0.1, True, False] for _ in range(48)]
        for j in (0, 1, 2, 3, 4, 5, 7):
            acts[j][3] = True
        self.assertEqual(commands({"actions": acts}), [48, 7, 2, 2, 1, 2, 1])
