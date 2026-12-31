import unittest

import dense_role_readout as r


class Role(unittest.TestCase):
    def test_exact_swaps_and_restore(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Use local offline image")
        g = np.arange(8 * 7, dtype=float).reshape(8, 7)
        g[:, 0] = g[:, 1] + np.arange(8)
        v = np.flip(g, 1).copy()
        old = g.copy(), v.copy()
        i = [2, 3, 6, 7]
        j = [0, 1, 4, 5]
        for arm, expected in (
            (r.BASE, i),
            (r.ZERO, [0] * 4),
            (r.SEMANTIC, [1, 0, 5, 4]),
            (r.WORD, j),
            (r.NEGATE, [-2, -3, -6, -7]),
            (r.VALUE, i),
        ):
            x, y = r.patch(g, v, arm)
            np.testing.assert_equal(x[j], g[j])
            np.testing.assert_equal(x[:, 2:], g[:, 2:])
            np.testing.assert_equal(x[:, 0] + x[:, 1], g[:, 0] + g[:, 1])
            np.testing.assert_equal(x[i, 0] - x[i, 1], expected)
            if arm == r.VALUE:
                np.testing.assert_equal(y[i, :2], v[[1, 0, 5, 4], :2])
                np.testing.assert_equal(y[j], v[j])
                np.testing.assert_equal(y[:, 2:], v[:, 2:])
            else:
                np.testing.assert_equal(y, v)
        np.testing.assert_equal(g, old[0])
        np.testing.assert_equal(v, old[1])
        with self.assertRaises(ValueError):
            r.patch(g[1:], v[1:], r.BASE)

    def test_independent_assessment(self):
        qs = list(r.probe.cases())
        labels = [1 if q["gold"] == "YES" else -1 for q in qs]
        rows = [[q["gold"] + " 111 1.0", 10, True] for q in qs]
        doc = {arm: labels[:] for arm in r.ARMS}
        doc["question"] = [1 if q["above"] else -1 for q in qs]
        doc["measurement"] = [1 if q["step"] > 0 else -1 for q in qs]
        doc[r.WORD] = [labels[i & ~2] for i in range(r.probe.N)]
        checks, stats = r.analysis(doc, rows)
        self.assertEqual(checks, [384, 384, "yes", 96, 192, 0, 192, 192])
        self.assertEqual(stats[r.BASE], [192, 0, 0, 96, 192, 0, 0])
        self.assertEqual(stats[r.WORD], [0, 0, 192, 0, 0, 0, 12])
        doc[r.BASE] = doc[r.WORD]
        self.assertEqual(r.analysis(doc, rows)[0][2], "no")

    def test_distinct_capture(self):
        jobs = list(r.jobs())
        self.assertEqual(len(jobs), 4)
        self.assertEqual(len({w.marker for w in jobs}), 4)
        for k in r.fit.FILES:
            stage = r.capture.study().stage(k)
            self.assertEqual(stage.N, 396)
            self.assertIn("n==396", stage.RUN)
            self.assertNotEqual(
                stage.marker(k), r.fit.trial.capture().stage(k).marker(k)
            )
