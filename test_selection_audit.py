"""Independent checks on splitting by skill, local selection, and donor controls."""

import unittest

import selection_audit as a


def example(depth=8):
    return {
        "cut": [4.0] * 16,
        "energy": [1.0] * 16,
        "layers": {
            str(i): [[1.0 if i % 2 else 4.0] * 16, [4.0] * 16] for i in range(depth)
        },
    }


class SelectionAudit(unittest.TestCase):
    def test_held_out_values_have_no_effect_on_choices(self):
        src, dst = example(), example()
        groups = list("abcd") * 4
        for i in range(8):
            src["layers"][str(i)][0] = [1.0 if not i % 2 else 4.0] * 16
            for j, k in enumerate(groups):
                if k == "b":
                    dst["layers"][str(i)][0][j] = 100.0 if i % 2 else 0.0
        results = dict(a.folds(dst, 8, groups, src))
        self.assertEqual([v[0] for v in results["b"]["selected"]], [1, 3, 5, 7])
        self.assertEqual([v[1] for v in results["b"]["selected"]], [-8] * 4)
        self.assertEqual([v[1] for v in results["b"]["borrowed"]], [2] * 4)
        self.assertEqual([v[0] for v in results["a"]["selected"]], [0, 2, 4, 6])
        self.assertRaises(ValueError, list, a.folds(dst, 8, groups, example(10)))
        self.assertRaises(ValueError, list, a.folds(dst, 8, groups[:-1]))

    def test_replication_uses_locked_layers_and_new_values(self):
        data = example()
        again = {
            "cut": [9.0] * 32,
            "energy": [1.0] * 32,
            "layers": {
                str(i): [[4.0 if i % 2 else 1.0] * 32, [4.0] * 32] for i in range(8)
            },
        }
        initial, details = a.audit("A", data, 8)
        self.assertEqual(len(details), 4)
        self.assertIn("| A | Quiet | 0 | 0 | 0 | +0.00000 | 16 | 0 |", initial)
        repeated, _ = a.audit("A", data, 8, repeat=again)
        self.assertIn("| A | Quiet | 0 | 16 | 16 | +2.00000 | 0 | 16 |", repeated)
        again["layers"]["0"][0].pop()
        self.assertRaises(ValueError, a.audit, "A", data, 8, repeat=again)
