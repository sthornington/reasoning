import unittest
from copy import deepcopy

import dense_region_sweep as study


def profile():
    return [{n: (0, 0, list(range(n))) for n in range(10, 33)} for _ in range(26)]


class RegionSweep(unittest.TestCase):
    def test_all_coalitions_and_rollback(self):
        bits = study.masks(profile())
        self.assertEqual(len(bits), 68)
        self.assertEqual(len(set(map(tuple, bits))), 64)
        for i, b in enumerate(bits[:64]):
            self.assertEqual(
                sum(x.bit_count() for x in b),
                50 * (i % 32).bit_count() + 10 * (i // 32),
            )
        rows = [[[0, 0.0, 0.0] for _ in range(112)] for _ in bits]
        doc = study.analyze(study.FIT, bits, 112, rows)
        self.assertEqual(doc["loss"], [[0, 0, 0]] * 64)
        for j in (-4, -3, -2, -1):
            altered = deepcopy(rows)
            altered[j][-1][0] = 1
            with self.assertRaises(ValueError):
                study.analyze(study.FIT, bits, 112, altered)

    def test_shared_cost_and_last_layer(self):
        loss = [
            5 + 2 * bool(j & 1) + 8 * ((j & 6) == 6) + 6 * ((j & 28) == 28)
            for j in range(32)
        ]
        result = study.marginal(loss)
        for value, expected in zip(result, [2, 4, 6, 2, 2], strict=True):
            self.assertAlmostEqual(value, expected)
        rows = [[x, x, x] for x in loss] + [[2 * x] * 3 for x in loss]
        doc = study.allocation(rows)
        self.assertEqual(doc["costs"][study.ALONE][0], [2, 0, 0, 0, 0])
        self.assertEqual(doc["costs"][study.JOINT][0], [2 * x for x in result])
        with self.assertRaises(ValueError):
            study.marginal(loss[:-1])

    def test_rank_assignment_and_budget(self):
        a = list(range(5))
        self.assertEqual(study.choice([a] * 3), [-1, -1, 0, 1, 1])
        self.assertEqual(study.choice([[0] * 5] * 3), [1, 1, 0, -1, -1])
        rules = study.allocation([[float(j)] * 3 for j in range(64)])["rules"]
        masks = study.masks(profile(), rules)
        self.assertEqual(len(masks), 17)
        for j, budget in enumerate(study.BUDGETS):
            for b in masks[1 + j * 6 : 7 + j * 6]:
                self.assertEqual(b[25].bit_count(), 33 - budget)
                for part in study.plan.a.PARTS:
                    self.assertEqual(
                        sum(b[i].bit_count() for i in part), len(part) * (33 - budget)
                    )
        with self.assertRaises(ValueError):
            study.widths(23, [1] * 5)

    def test_contrast_is_invariant_to_offset(self):
        scores = [[0, 0.0, float(j)] for j in [-1, 1, -1, 1, 1, -1, 1, -1]]
        self.assertEqual(study.gap(scores), [2] * 4)
        reference = scores * 8 + [[0, 0.0, 0]] * 48
        changed = (
            [[0, 0.0, v + 17] for _, _, v in scores] * 8
            + [[0, 1.0, 0]] * 24
            + [[0, 3.0, 0]] * 24
        )
        self.assertEqual(study.costs([reference, changed]), [[0, 0, 0], [0, 1, 3]])
