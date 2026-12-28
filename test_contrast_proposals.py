"""Compare the gate derivative with the exact difference of two objectives."""

import unittest

import torch

import block_trade as z
import contrast_proposals as c


class Contrast(unittest.TestCase):
    def test_difference(self):
        labels = [0, 1] * 6 + [2] * 12 + [3] * 12
        logits = torch.randn(100, 6, dtype=torch.float64, requires_grad=True)
        both = []
        for pooled in (False, True):
            targets = torch.full_like(logits, 1 / 6)
            z.actions.assign(targets, labels, pooled)
            both.append(-(targets * logits.log_softmax(-1)).sum() / 100)
        expected = both[0] - both[1]
        actual = torch.tensor(0.0)
        for start in range(100, 0, -8):
            rows = list(range(start - 1, max(start - 9, -1), -1))
            if max(rows) < 64:
                continue
            indices, candidates = c.columns(logits[rows], rows, labels)
            actual = actual + c.difference(candidates, indices)
        torch.testing.assert_close(expected, actual)
        dx = torch.autograd.grad(expected, logits)[0]
        dy = torch.autograd.grad(actual, logits)[0]
        torch.testing.assert_close(dx, dy)
        torch.testing.assert_close(dy.sum(0), torch.zeros_like(dy[0]))
        torch.testing.assert_close(dy[:64], torch.zeros_like(dy[:64]))

    def test_assignment(self):
        rows = [[int(i == j) for j in range(3)] for i in range(3) for _ in range(12)]
        self.assertEqual(c.gap(rows), [2] * 12)
        # A large shared preference and arbitrary row offsets cannot alter assignments.
        offset = [
            [v + 100 * j - i for j, v in enumerate(r)] for i, r in enumerate(rows)
        ]
        self.assertEqual(c.gap(offset), c.gap(rows))
        self.assertEqual(c.gap([[0] * 3] * 36), [0] * 12)
        rows[0], rows[12] = rows[12], rows[0]
        self.assertEqual(c.gap(rows)[0], -2)
        self.assertRaises(ValueError, c.gap, rows[:-1])

    def test_exchange(self):
        before = [[1, 3, 4]]
        full = [[0, 1, 2, 3, 1000]]
        self.assertEqual(c.legal(before, full), [1, 3, -1, 1])
        norm, cos = c.geometry(before, full, [[9, 7, 5, 3, 0]])
        self.assertAlmostEqual(norm, 2)
        self.assertAlmostEqual(cos, -1)

    def test_dependencies(self):
        for n in z.t.WIDTHS:
            for teacher in z.TEACHERS:
                guide = teacher + "-contrast"
                task = z.job(n, guide)
                self.assertEqual(
                    task.requires[1:],
                    tuple(
                        z.marker(n, teacher + "-" + s) for s in ("matched", "pooled")
                    ),
                )

    def test_cross_run_statistics(self):
        g = [[0, 1, 2], [3, 4, 5]]
        a = [[1.0, 0, 0, 1], [2.0, 1, 0, 2]]
        b = [[1.0001, 0, 0, 1], [2.0, 1, 0, 2]]
        self.assertEqual(c.compare_runs(a, b, g), (2, 0))
        self.assertEqual(c.compare_runs(b, a[::-1], g)[0], 0)
        self.assertAlmostEqual(c.compare_runs(b, a, g)[1], 0.0001)
        self.assertRaises(ValueError, c.compare_runs, a, [], g)
