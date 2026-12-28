"""Tests for exact prefix agreement and the conflicting calculation control."""

import unittest

import state_trace as t


class Trace(unittest.TestCase):
    def setUp(self):
        self.rows = [([1], [3, 4, 5], [10, 2]), ([6], [3, 7, 8], [11, 2])]
        self.tests = list(t.tasks(self.rows))
        self.out = [list(y) for _, y in self.tests]
        # Under the contradictory calculation choose its answer, not the prompt's.
        for i in (2, 6):
            self.out[i] = self.out[i + 1].copy()

    def result(self):
        return dict(zip(t.COLUMNS, t.score(self.rows, self.out)[0], strict=True))

    def test_exchanged_calculation(self):
        self.assertEqual(self.tests[2], ([1, 3, 7, 8, 35], [10, 2]))
        self.assertEqual(self.tests[3], ([1, 3, 7, 8, 35], [11, 2]))
        result = self.result()
        self.assertTrue(result["whole"] and result["switch"])
        self.assertFalse(result["resist"])
        self.out[2] = [10, 2]
        self.assertRaises(ValueError, self.result)
        self.out[3] = [10, 2]
        self.assertFalse(self.result()["follow"])
        self.assertFalse(self.result()["switch"])

    def test_right_pivot_wrong_start(self):
        self.out[0][0] = 0
        result = self.result()
        self.assertTrue(result["given"] and result["pivot"])
        self.assertFalse(result["prefix"] or result["through"] or result["whole"])
        self.out[0].pop()
        self.assertRaises(ValueError, self.result)

    def test_end_and_first_differing_token(self):
        self.out[4][-1] = 7
        result = self.result()
        self.assertTrue(result["close"])
        self.assertFalse(result["given"] or result["whole"] or result["switch"])
        self.out[4][1] = 0
        result = self.result()
        self.assertTrue(result["prefix"])
        self.assertFalse(result["pivot"] or result["work"])

    def test_splits_and_prerequisites(self):
        qs = [q for name in t.SPLITS for pair in t.problems(name) for q, _, _ in pair]
        self.assertEqual(len(set(qs)), 128)
        for arm, job in zip(t.w.ARMS, t.jobs(), strict=True):
            self.assertIn(t.w.marker(arm), job.requires)
            self.assertNotEqual(t.w.marker(arm), job.marker)
