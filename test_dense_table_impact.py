import unittest

import dense_stream_readout as d
import dense_stream_table as t


class TestReadout(unittest.TestCase):
    def test_ties_keep_first_token_and_chunks_must_be_contiguous(self):
        import numpy as np

        w = t.Winners(2, ["x"])
        w.add("x", 0, np.array([[1, 2], [2, 0]]))
        with self.assertRaises(ValueError):
            w.add("x", 1, np.ones((2, 1)))
        w.add("x", 2, np.array([[2, 1], [1, 3]]))
        self.assertEqual(w.finish(4)["x"], [1, 3])
        with self.assertRaises(ValueError):
            w.finish()

    def test_grouped_product_equals_actual_slice(self):
        import numpy as np

        rng = np.random.default_rng(129)
        a = rng.standard_normal((9, 3072))
        b = rng.standard_normal((13, 3072))
        y, parts = t.split_columns(a, b)
        for j in (0, 4, 11):
            self.assertTrue(
                np.allclose(y - parts[j], t.p.keep(a, 1, j) @ t.p.keep(b, 1, j).T)
            )

    def test_shift_no_leakage_between_kinds(self):
        import numpy as np

        x = np.arange(256).reshape(256, 1)
        groups = d.combine(np.zeros_like(x), x)
        self.assertEqual(groups[d.SHIFT][::64].ravel().tolist(), [63, 127, 191, 255])
        self.assertTrue(np.array_equal(x, groups[d.FULL]))

    def test_actions_missing_overlap_and_card_placement(self):
        fact, web, yes = (t.ACTIONS[k] for k in ("FACT", "WEB", "YES"))
        y = [yes, yes, fact, yes, web, fact, web, yes] * 8
        old = y.copy()
        old[4::8] = [fact] * 8
        self.assertEqual(d.supplied(old, y), [0, 8, 0, 8, 8, 8, 8, 8, 0])
        ref = [1] * 192 + y
        self.assertEqual(t.stats(ref, ref, y), [0, 0, 0, 0, 64, 0, 0, 8, 32])
        self.assertEqual(
            t.stats(ref, [1] * 192 + old, y), [0, 0, 0, 8, 56, 8, 0, 0, 24]
        )

    def test_distinct_disagreement_and_action_denominators(self):
        ref = [3] * 256
        data = {k: ref.copy() for k in (*d.MODES, "runtime")}
        self.assertEqual(d.score(ref, data, ref[-64:])["tests"], [None, None, True])
        data[d.BASE][0:100] = [2] * 100
        data[d.BASE][-8:] = [0] * 8
        data[d.SHIFT] = data[d.BASE].copy()
        data[d.FULL][0:90] = [2] * 90
        self.assertEqual(d.score(ref, data, ref[-64:])["tests"], [False, True, True])
        data[d.FULL][192] = 2
        self.assertEqual(d.score(ref, data, ref[-64:])["tests"], [False, True, False])
        data[d.SHIFT][-8:] = [3] * 8
        self.assertEqual(d.score(ref, data, ref[-64:])["tests"], [False, False, False])

    def test_readout_job_dependencies(self):
        jobs = list(d.jobs())
        self.assertEqual(len(jobs), 9)
        for job in jobs[1:]:
            self.assertIn(t.DONE, job.requires)
