"""Check labels, independent component predictions, cancellation and truncation."""

import unittest

import digit_parts as p
import digit_truncated as tr


class TestComponents(unittest.TestCase):
    def test_balanced_signed_labels(self):
        rows = tr.v.panel()
        labels = p.labels(rows)
        self.assertEqual(len(labels), 800)
        self.assertTrue(all((a + b) % 10 == c for a, b, c in labels))
        q, w, answer = rows[0]
        self.assertRaises(
            ValueError, p.labels, [(q, w, str(int(answer) - 1)), *rows[1:]]
        )
        self.assertRaises(ValueError, p.labels, [rows[1], *rows[1:]])

    def test_linear_readers_and_external_sum(self):
        import torch

        y = torch.tensor(p.labels(p.f.cases()[:400]))
        x = torch.nn.functional.one_hot(y[:, :2], 10).float().flatten(1)
        result = p.cross(x, y)
        self.assertEqual(result["both"], [[100, 50]] * 4)
        self.assertEqual(result["combined"], result["both"])
        self.assertEqual([n for n, _ in result["control"]], [10] * 4)
        self.assertLess(sum(n for n, _ in result["direct"]), 200)
        cancelling = (y + torch.tensor([1, -1, 0])) % 10
        stats = p.score(cancelling, y)
        self.assertEqual(stats["both"], [[0, 0]] * 4)
        self.assertEqual(stats["combined"], [[100, 50]] * 4)

    def test_validation(self):
        stats = {k: [[90, 40]] * 4 for k in p.KEYS}
        table = {str(i): dict.fromkeys(p.f.POSITIONS, stats) for i in p.f.SITES}
        p.validate(table)
        stats["combined"] = [[80, 40]] * 4
        self.assertRaises(ValueError, p.validate, table)
        stats["combined"] = [[90, 39]] * 4
        self.assertRaises(ValueError, p.validate, table)

    def test_input_ends_at_measured_position(self):
        rows = [([10, 11, 12, 13], (0, 2, 3), 777)]
        for j, n in enumerate([1, 3, 4]):
            tokens, _ = tr.truncate(rows, j)[0]
            self.assertEqual(tokens, list(range(10, 10 + n)))
        self.assertRaises(ValueError, tr.truncate, [([10], (0, 0, 0), 77)], 0)
        self.assertRaises(ValueError, tr.truncate, rows, -1)
