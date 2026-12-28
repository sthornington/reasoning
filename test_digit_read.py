"""Tests for training-only digit probes, controlled refits and deployment."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import digit_edit as edit
import digit_read as f


class OwnDigits(unittest.TestCase):
    def test_balanced_and_independent(self):
        rows = f.cases()
        f.verify(rows)
        self.assertEqual(len({q for q, _, _ in rows}), 800)
        for i, (q, work, ans) in enumerate(rows):
            ex = SimpleNamespace(
                prompt=q,
                uid="digit-fit-only",
                answer=ans,
                domain="balance" if i // 100 % 2 == 0 else "grid",
            )
            self.assertEqual(f.s.lessons.calculate(ex), work)
        rows[1] = rows[2]
        self.assertRaises(ValueError, f.verify, rows)

    def test_decoder_has_intercept_and_uses_training_only(self):
        import torch

        y = torch.eye(10).repeat(40, 1)
        pred = f.decode(y, y, y.roll(2, 0))
        self.assertTrue(torch.equal(pred.argmax(1), y.roll(2, 0).argmax(1)))
        torch.testing.assert_close(f.decode(y + 2, y, y.roll(2, 0) + 2), pred)
        self.assertRaises(ValueError, f.decode, y[:-1], y, y)
        self.assertRaises(ValueError, f.decode, y * 0, y, y)
        labels = f.labels(f.cases())
        answers = torch.tensor([y for _, y in labels])
        x = torch.eye(10)[answers]
        out = f.probe(x, labels)
        self.assertEqual(out["answer"], [[100, 50]] * 4)
        self.assertEqual([s for s, p in out["input"]], [10] * 4)
        self.assertLess(sum(s for s, p in out["shuffled"]), 100)

    def test_digit_targets_and_controls(self):
        import torch

        labels = [v for _, v in f.labels(f.cases()[:400])]
        y = torch.eye(10)[labels]
        good, shifted, inverted = (edit.targets(y, labels, k) for k in edit.FILES)
        torch.testing.assert_close(good, y - 0.1)
        torch.testing.assert_close(inverted, -good)
        torch.testing.assert_close(shifted, good.roll(5, 1))
        self.assertRaises(ValueError, edit.targets, y, [0] * 400, "units-real")

    def test_intervention_is_restricted_to_final_position(self):
        import torch

        module = torch.nn.Identity()
        blocks = [SimpleNamespace(mlp=SimpleNamespace(down_proj=module))]
        x = torch.arange(1, 19).float().reshape(2, 3, 3)
        rows = [([1, 2], [], 0), ([1, 2, 3], [], 1)]
        old = [(torch.eye(3), torch.zeros(3, 3))]
        new = [(torch.eye(3), torch.eye(3))]
        with (
            patch.object(edit.s.n.base.core, "layers_of", return_value=blocks),
            patch.object(f, "SITES", (0,)),
        ):
            with edit.last_only(None, old, new, rows):
                actual = module(x)
            expected = x.clone()
            expected[[0, 1], [1, 2]] += edit.s.d.adapter(x, *new[0])[[0, 1], [1, 2]]
            torch.testing.assert_close(expected, actual)
            with self.assertRaises(ValueError), edit.last_only(None, old, new, rows):
                module(x[:1])
            self.assertFalse(module._forward_hooks)

    def test_each_arm_points_to_new_origin(self):
        import campaign
        import layer_reserve as reserve
        import state_completion as c
        import state_tools as t

        jobs = {j.key: j for j in campaign.plan()}
        for k in edit.FILES:
            self.assertEqual(reserve.adapter_base(k), f.b.path(f.b.BASE))
            self.assertEqual(t.adapter_files(k)[1], edit.path(k))
            self.assertTrue(c.marker(k))
            for key in ("state-completion-", "state-tool-direct-", "layer-reserve-"):
                self.assertIn(edit.DONE, jobs[key + k].requires)
            self.assertIn(reserve.marker(k), jobs["state-transfer-" + k].requires)
