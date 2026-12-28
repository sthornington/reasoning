"""Test sequence alignment, component weights, coupled controls and downstream jobs."""

import copy
import unittest

import torch

import argument_fit as f


class Requests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            (
                [8, 7, 8][: 2 + i % 2],
                [4, 5, 3] if i % 4 != 1 else [2, 1, 3, 4],
                (1, 2) if i % 4 >= 2 else None,
            )
            for i in range(48)
        ]

    def test_causal_positions(self):
        for (x, (i, j)), target, index in f.a.batches(self.rows, 0, 8, "cpu"):
            k = 0
            for n, (size, _) in enumerate(index):
                prefix, cmd, _ = self.rows[n]
                self.assertEqual(target[k : k + size].tolist(), cmd)
                self.assertEqual(i[k : k + size].tolist(), [n] * size)
                for pos in range(size):
                    self.assertEqual(
                        x[n, : j[k + pos] + 1].tolist(), prefix + cmd[:pos]
                    )
                k += size

    def test_gradient_matches_score(self):
        actions = []
        loss = 0
        for _, y, index in f.a.batches(self.rows, 0, 8, "cpu"):
            logits = torch.zeros(len(y), 10, requires_grad=True)
            v, records = f.a.costs(logits, y, index)
            v.backward()
            actions.extend(records)
            loss += v.detach().item()
            # Equal opening weight, then equal total tail mass despite length.
            self.assertAlmostEqual(float(logits.grad[0, 4]), -0.9 / 192)
            self.assertAlmostEqual(float(logits.grad[4, 1]), -0.9 / 576)
            self.assertAlmostEqual(float(logits.grad[8, 5]), -0.9 * (1 / 384 + 1 / 96))
        panel = {"actions": actions, "reason": [0] * 64}
        self.assertAlmostEqual(loss, f.a.objective(panel), places=6)
        bad = copy.deepcopy(panel)
        bad["actions"][2][5:] = [True, True]
        self.assertRaises(ValueError, f.a.parts, bad)
        bad["actions"][2][5:] = [True, False]
        bad["actions"][0][1] = float("nan")
        self.assertRaises(ValueError, f.a.parts, bad)

    def test_copied_vs_correct(self):
        _, target, index = next(f.a.batches(self.rows, 0, 8, "cpu"))
        logits = torch.nn.functional.one_hot(target, 10).float()
        logits[8, 2] = 2
        _, records = f.a.costs(logits, target, index)
        self.assertEqual(records[2][2:4], [True, False])
        self.assertEqual(records[2][5:], [False, True])
        self.assertEqual(records[3][5:], [True, False])
        index[2] = (3, (0, 2))
        self.assertRaises(ValueError, f.a.costs, logits, target, index)

    def test_queue(self):
        import campaign

        jobs = list(campaign.plan())
        pos = {j.marker: i for i, j in enumerate(jobs)}
        by_key = {j.key: i for i, j in enumerate(jobs)}
        for n in f.t.WIDTHS:
            for teacher in f.GUIDES:
                job = f.job(n, teacher)
                index = pos[job.marker]
                self.assertEqual(jobs[index], job)
                for dep in job.requires:
                    self.assertLess(pos[dep], index)
                for k in f.keys(n, teacher):
                    self.assertEqual(f.t.receipt(k), job.marker)
                    for prefix in (
                        "state-tool-direct",
                        "independent-direct",
                        "independent-deliberating",
                        "layer-reserve",
                        "work-repeat",
                    ):
                        self.assertGreater(by_key[prefix + "-" + k], index)
                    self.assertLess(
                        by_key["layer-reserve-" + k], by_key["work-repeat-" + k]
                    )

    def test_report_compares_the_same_prompts(self):
        import argument_progress as ap

        panel = {
            "actions": [
                [0.1, 0.2, True, True] + ([0.3, True, False] if i % 4 >= 2 else [])
                for i in range(48)
            ],
            "reason": [0.4] * 64,
        }
        before = copy.deepcopy(panel)
        before["actions"][2] = [0.1, 0.2, True, False, 0.7, False, True]
        panel["actions"][6] = [0.1, 0.2, True, False, 0.7, False, True]
        panel["actions"][3] = [0.1, 0.2, False, False, 0.7, False, True]
        self.assertEqual(
            ap.actions(panel, before), [47, 12, 12, 11, 11, 10, 11, 1, 11, 1]
        )
        self.assertEqual(ap.count([[0, 3], [1, 3]], [[1, 3], [1, 3]]), 1)
