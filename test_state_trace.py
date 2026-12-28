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

    def test_deployment_inputs_hide_answer(self):
        import state_completion as c

        self.assertEqual(c.prompts(self.rows, "self"), [[1], [6]])
        self.assertEqual(c.prompts(self.rows, "direct"), [[1, 35], [6, 35]])
        self.assertEqual(c.prompts(self.rows, "given")[0], [1, 3, 4, 5, 35])
        self.assertEqual(c.prompts(self.rows, "exchanged")[0], [1, 3, 7, 8, 35])
        self.assertRaises(ValueError, c.prompts, self.rows, "other")

    def test_live_scores_require_completion_and_both_directions(self):
        import state_completion as c

        rows = [[" a ", 2, True], ["B", 2, True]]
        data = {m: rows for m in c.MODES}
        data["exchanged"] = rows[::-1]
        data["direct"] = [["", 24, False], rows[1]]
        score = c.score(data, ["A", "B"])
        self.assertEqual(score["switch"], {0})
        self.assertFalse(score["direct"] or score["exchanged"])
        data["given"] = [["a", 24, False], rows[1]]
        self.assertRaises(ValueError, c.score, data, ["A", "B"])

    def test_cached_triples_keep_digest_after_json(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import state_completion as c

        with (
            TemporaryDirectory() as d,
            patch.object(c, "INPUTS", Path(d) / "test.json"),
            patch.object(c, "PINNED", c.digest(self.rows)),
        ):
            c.write(c.INPUTS, self.rows)
            self.assertEqual(c.cached(), self.rows)
            self.rows[0][0].append(0)
            c.write(c.INPUTS, self.rows)
            self.assertRaises(ValueError, c.cached)

    def test_copy_audit_compares_order_and_overlap(self):
        import state_completion as c

        self.assertEqual(c.audit(self.rows), [(False, False, True)])
        rows = [([3, 4], [1, 4], [4]), ([3, 7], [1, 7], [7])]
        self.assertEqual(c.audit(rows), [(True, True, False)])
        rows[1][2][0] = 8
        self.assertEqual(c.audit(rows), [(True, False, False)])
        self.assertRaises(ValueError, c.audit, rows[:1])

    def test_condition_changes_are_paired_across_levels(self):
        import state_completion as c

        stats = {"self": {0, 4, 32}, "given": {0, 48, 4}, "switch": {48, 4}}
        ops = list(c.operations(stats))
        self.assertEqual(ops[0], ("Arithmetic", 2, 2, 1, 1, 1))
        self.assertEqual(ops[1], ("Order", 1, 1, 0, 0, 1))
        self.assertEqual(ops[3], ("Correction", 0, 0, 0, 0, 0))
