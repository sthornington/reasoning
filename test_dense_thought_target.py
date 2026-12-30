import unittest

import dense_thought_target as target


class DeliberationTest(unittest.TestCase):
    def test_score_prefix_contains_no_final_answer(self):
        z, flag = target.boundary([43, 12, 17], [731, 14, 13, 42, 88])
        self.assertTrue(flag)
        self.assertEqual(z, [43, 12, 17, 731, 14, 13, 6566, 1058])
        alt, _ = target.boundary([43, 12, 17], [731, 14, 13, 43, 12, 13])
        self.assertEqual(z, alt)
        w, flag = target.boundary([43, 12, 17], [731, 14])
        self.assertFalse(flag)
        self.assertEqual(w, z)
        with self.assertRaises(ValueError):
            target.boundary([12, 13], [14])

    def test_no_split_prefills(self):
        p = [list(range(40 + i * 25)) for i in range(36)]
        batches = [p[b] for b in target.slices(p)]
        self.assertEqual([row for batch in batches for row in batch], p)
        for b in batches:
            self.assertLessEqual(len(b), 16)
            self.assertLessEqual(sum(map(len, b)), 2800)

    def test_incomplete_work_is_not_an_answer(self):
        k = target.ORDER[0]
        data = {"name": k, "seconds": 100, "rows": [["YES", 20, True, True]] * 128}
        target.validate(data, k)
        data["rows"][8] = ["NO", 768, False, True]
        with self.assertRaises(ValueError):
            target.validate(data, k)
        data["rows"][8] = ["", 768, False, False]
        target.validate(data, k)
        with self.assertRaises(ValueError):
            target.validate(dict(data, runs=[]), k)

    def test_planned_after_frozen_panels(self):
        self.assertEqual(target.ORDER[-1], target.TRAIN)
        self.assertIn(target.a.DONE, target.job().requires)
