from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import rule_keep_turns as k


class Turns(TestCase):
    def test_protection_and_sham(self):
        import torch

        torch.manual_seed(21532)
        x = torch.randn(39, 96)
        q = torch.linalg.qr(torch.randn(96, 16)).Q
        a = torch.randn(8, 96).half() * 0.01
        b = torch.randn(80, 8).half() * 0.02
        current = a.clone()
        current[4:] += torch.randn(4, 96).half() * 0.025
        results, stats = k.protect(x, q, (a, b), (current, b), 16)
        self.assertLess(abs(stats[0][0] / stats[1][0] - 1), 0.01)
        self.assertLess(stats[0][3], 0.001)
        self.assertGreater(stats[1][3], 0.5)
        for name, (after, out) in results.items():
            self.assertTrue(torch.equal(b, out))
            self.assertTrue(torch.equal(after[:4], a[:4]))
            self.assertLess(
                (x[::13] @ (after.float() - current.float()).T).norm().item(), 0.001
            )
            self.assertLess(
                ((after.float() - current.float()) @ q).norm().item(), 0.001
            )
            if name == k.ARMS[0]:
                other = x[(torch.arange(len(x)) % 13) != 0]
                self.assertLess(
                    (other @ (after.float() - a.float()).T).norm().item(), 0.004
                )
        self.assertRaises(ValueError, k.protect, x, q, (a, b), (a, b), 16)

    def test_prefix_hook_and_rollback(self):
        import torch

        torch.manual_seed(9)
        down = torch.nn.Linear(8, 8, bias=False)
        layer = SimpleNamespace(mlp=SimpleNamespace(down_proj=down))
        x = torch.randn(2, 5, 8)
        weights = [(torch.randn(4, 8), torch.randn(8, 4))]
        old = [(torch.randn(4, 8), weights[0][1])]
        inputs = [([("a", [1, 2], [3, 4]), ("b", [1, 2, 3], [5])], (x,))]
        outputs = []

        def predict(engine, batch):
            outputs.append(down(batch[0]))
            return [3, 4, 1], [0.0, 0.0, 1.0]

        with (
            patch.object(k, "SITES", (0,)),
            patch.object(k.m.base.core, "layers_of", return_value=[layer]),
            patch.object(k.c.rank, "predictions", predict),
            torch.no_grad(),
        ):
            base = down(x)
            original, _ = k.forward(None, inputs, weights, record=True)
            self.assertEqual(original[0][2:4], (True, True))
            self.assertEqual(original[1][2:4], (False, False))
            k.forward(None, inputs, old)
            k.forward(None, inputs, weights, replace=old)
            expected = outputs[0].clone()
            expected[0, 1] = outputs[1][0, 1]
            expected[1, 2] = outputs[1][1, 2]
            self.assertTrue(torch.equal(outputs[-1], expected))
            self.assertTrue(torch.equal(down(x), base))
            self.assertFalse(down._forward_hooks)

    def test_comparisons(self):
        group = [(s, 2, True, True, 0.5) for s in k.KINDS]
        new = group.copy()
        new[3] = (k.KINDS[3], 1, False, False, 0.7)
        self.assertEqual(k.compare(group, new)[3], [1, 1, 0, 0, 0, 1, 0.7])
        self.assertRaises(ValueError, k.compare, group, group[::-1])
        self.assertRaises(ValueError, k.compare, group, new[:-1])

    def test_queue_and_diagnostics(self):
        import campaign
        import rule_anchor_trial as t
        import rule_kept_report as report

        queue = [j.marker for j in campaign.sequence_jobs()]
        for name in (*k.ARMS, t.KEEP_RESET):
            for panel in t.live.PANELS if name == t.KEEP_RESET else t.PANELS:
                job = t.job(name, panel)
                self.assertEqual(queue.count(job.marker), 1)
                for dep in (*job.requires, t.marker(k.PARENT, panel)):
                    if dep in queue:
                        self.assertLess(queue.index(dep), queue.index(job.marker))
        data = {
            "sites": [
                [s, [0.1, 0.001, 0.001, 0.01], [0.1, 0.001, 0.001, 1.1]]
                for s in k.SITES
            ],
            "files": {
                j: {"native": [[2, 0, 1.0, 1.0]] * 8, "bytes": 7, "sha256": j}
                for j in k.ARMS
            },
            "tests": {
                j: [[48, 0, 13, 6, 0, 0, 0.5] for _ in k.KINDS]
                for j in (*k.ARMS, k.PARENT, k.SHIELD, "last")
            },
        }
        k.validate(data, 7)
        with (
            patch.object(k, "DONE", SimpleNamespace(exists=lambda: True)),
            patch.object(k, "checked", return_value=data),
        ):
            rendered = report.diagnostics()
            self.assertEqual(sum("| Card plus relevant |" in l for l in rendered), 5)
        data["tests"]["last"][0][4] = 4
        self.assertRaises(ValueError, k.validate, data, 7)
