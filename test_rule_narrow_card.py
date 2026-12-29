from unittest import TestCase
from unittest.mock import patch

import rule_narrow_card as c


class Card(TestCase):
    def test_equal_strength_protected_edits(self):
        import torch

        torch.manual_seed(179)
        features = torch.randn(48, 64)
        q = torch.linalg.qr(torch.randn(64, 8)).Q
        labels = [(1, 1, 0), (0, 1, 1), (0, 0, 0)] * 16
        r = c.edit_rows(features, labels, q)
        self.assertLess((r @ q).norm().item(), 1e-5)
        self.assertGreater(
            (features @ r.T)[:, 0].reshape(-1, 3)[:, 0].mean().item(), 0.8
        )
        torch.testing.assert_close(r.norm(dim=1), r[0].norm().expand(3))
        a, b = torch.randn(8, 64).half() * 0.02, torch.randn(11, 8).half() * 0.2
        g = torch.randn(11)
        v, d, predicted = c.direction(b[:, 4:], g, 4)
        self.assertAlmostEqual(float(g @ d), min(c.GAIN, predicted), places=4)
        edits, sizes = c.changes((a, b), v, r)
        self.assertEqual(tuple(edits), c.ARMS)
        self.assertLess(max(abs(s / sizes[0] - 1) for s in sizes), 0.01)
        for after, output in edits.values():
            self.assertTrue(torch.equal(after[:4], a[:4]))
            self.assertTrue(torch.equal(output, b))
        self.assertRaises(ValueError, c.direction, b[:, 4:], torch.zeros_like(g), 4)

    def test_gradients_never_target_earlier_positions(self):
        from types import SimpleNamespace

        import torch

        torch.manual_seed(7)
        layers = [
            SimpleNamespace(
                mlp=SimpleNamespace(down_proj=torch.nn.Linear(8, 8, bias=False))
            )
            for _ in range(2)
        ]
        batch = (None, (torch.tensor([0, 1]), torch.tensor([2, 4]), None))
        src = torch.randn(2, 5, 8)
        g = torch.randn(8)

        def margin(model, inputs):
            y = src
            for layer in layers:
                y = layer.mlp.down_proj(y)
            for i, j in enumerate((2, 4)):
                self.assertTrue(torch.isfinite(y[i, j]).all())
            return y[inputs[1][0], inputs[1][1]] @ g

        params = [(None, torch.randn(8, 6)) for _ in layers]
        with (
            torch.no_grad(),
            patch.object(c, "SITES", [0, 1]),
            patch.object(c, "RANK", 3),
            patch.object(c, "margin", margin),
            patch.object(c.m.base.core, "layers_of", return_value=layers),
        ):
            original = margin(None, batch)
            dirs = c.gradients(None, [batch, batch], params)
            effects = c.signed(None, [batch], dirs, list(dirs))
            for i in dirs:
                self.assertAlmostEqual(effects[i][2], min(c.GAIN, dirs[i][2]), places=5)
                self.assertFalse(layers[i].mlp.down_proj._forward_hooks)
            self.assertTrue(torch.equal(original, margin(None, batch)))

    def test_pairs_and_prompts(self):
        group = [(k, [1] * 13, [2] * 5) for k in c.KINDS]
        slots, targets = c.sampled(group)
        self.assertEqual(
            [(ix, t) for ix, t in zip(slots, targets, strict=True) if any(t)],
            [((0, 12), (1.0, 1.0, 0.0)), ((1, 12), (0.0, 1.0, 1.0))],
        )
        data = [(k, True, i % 2 == 0, 0.4) for i, k in enumerate(c.KINDS)]
        self.assertEqual(c.summary(data)["pairs"], [[1, 0]] * 3)
        self.assertRaises(ValueError, c.summary, data[:-1])
        self.assertRaises(ValueError, c.remove_measurement, {"user": "invalid"})
        self.assertRaises(ValueError, c.select, {0: float("inf")}, 1)
        self.assertEqual(c.select({3: 2.0, 9: 2.0, 6: 1.0}, 2), [3, 9])

    def test_deployment_order(self):
        import campaign
        import rule_anchor_trial as t

        jobs = list(campaign.sequence_jobs())
        ms = [j.marker for j in jobs]
        self.assertEqual(ms.count(c.DONE), 1)
        for job in t.deployments(c, t.CARD_RESET):
            self.assertEqual(ms.count(job.marker), 1)
            self.assertLess(ms.index(c.DONE), ms.index(job.marker))
            panel = job.command[-1]
            for name in ("bare", c.PARENT):
                self.assertIn(t.marker(name, panel), job.requires)
                self.assertLess(ms.index(t.marker(name, panel)), ms.index(job.marker))
            if panel == "fresh":
                for key in t.live.PANELS:
                    self.assertIn(t.marker(t.CARD_RESET, key), job.requires)
        for name in c.ARMS:
            self.assertLess(
                ms.index(t.marker(name, "fresh")), ms.index(t.marker(name, "locked"))
            )
        self.assertRaises(ValueError, t.marker, t.CARD_RESET, "fresh")

    def test_match_by_question_and_direction(self):
        import rule_narrow_report as report

        qs, rows = [], []
        for condition in ("absent", "other"):
            for i in range(24) if condition == "absent" else reversed(range(24)):
                uid = condition + str(i)
                qs.append(
                    {
                        "uid": uid,
                        "condition": condition,
                        "name": i // 2,
                        "above": i % 2,
                        "observation": condition,
                        "threshold": 7,
                    }
                )
                ok = i < 10 if condition == "absent" else i >= 5
                rows.append({"uid": uid, "actions": [("facts" if ok else "web",)]})

        def score(q, actions, *args):
            ok = actions[0][0] == "facts"
            return {"first": ok, "minimal": ok and q["above"]}

        with patch.object(report.errors.e, "score", score):
            result = report.comparisons(qs, rows, None, None)
            self.assertEqual(result["No card"], [14, 10, 19, 5, 5, 10, 3, 14])
            qs[25]["threshold"] = 1
            self.assertRaises(ValueError, report.comparisons, qs, rows, None, None)
