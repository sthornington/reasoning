import unittest

import dense_recall_fit as f

tr, s = f.tr, f.s


class Distill(unittest.TestCase):
    def test_split(self):
        book, rows = s.cases()
        self.assertEqual(len(rows), 192)
        self.assertEqual(s.cases()[1], rows)
        fit, check = rows[: s.N], rows[s.N :]
        for key in ("name", "card", "month", "observation"):
            self.assertFalse(
                {q[key] for _, q, _, _ in fit} & {q[key] for _, q, _, _ in check}
            )
        for group in (fit, check):
            keys = [k for k, *_ in group]
            self.assertEqual(s.a.paired(set(keys)), (48, 48, 24))
            for _, q, _, ps in group:
                self.assertNotIn("Action FACT", ps["short"][1])
                self.assertIn("Action FACT " + q["name"], ps["target"][1])
                self.assertNotIn("Action FACT " + q["name"], ps["other"][1])
                self.assertEqual(
                    len({v[1].split("Lookups remaining:")[-1] for v in ps.values()}), 1
                )
                self.assertIn(q["name"], book.TOPICS)

    def test_ranking(self):
        a = [1.0] * 26
        b = a.copy()
        a[2], a[8], b[8] = 0.1, 0.5, 0.5
        self.assertEqual(tr.ranking([a, b]), 8)
        self.assertEqual(tr.ranking([b, b]), 8)
        b[0] = 0.5
        self.assertEqual(tr.ranking([b, b]), 0)
        with self.assertRaises(ValueError):
            tr.ranking([a, b[:25]])

    def test_deployment(self):
        self.assertNotIn(f.CROSS, f.arms(f.j.WIDE))
        self.assertIn(f.CROSS, f.arms(f.j.NARROW))
        self.assertNotIn(f.ORIGINAL, f.arms(f.j.WIDE))
        with self.assertRaises(ValueError):
            f.key(f.j.WIDE, f.CROSS)
        self.assertEqual(
            set(f.job().requires), {x.marker for x in list(tr.jobs())[-2:]}
        )
        for w in f.j.WIDTHS:
            self.assertIn("kqv_out-", tr.source(w))
            self.assertIn("attn_out-", tr.source(w))

    def test_solution(self):
        import numpy as np

        rng = np.random.default_rng(123)
        x = rng.normal(size=(32, 8))
        y = rng.normal(size=(32, 6))
        guards = rng.normal(size=(9, 8))
        plan = f.design(x, guards)
        a, b = f.factors(plan, y)
        got = (a.astype(float).T @ b.astype(float).T) * (f.u.ALPHA / len(a))
        # Independent augmented least-squares reference followed by a rank-four SVD.
        z = np.vstack((x, guards))
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        z = np.vstack((z / norms, np.eye(8) * np.sqrt(f.PENALTY)))
        target = np.vstack([y / norms[:32], np.zeros((17, 6))])
        full = np.linalg.lstsq(z, target, rcond=None)[0]
        _, _, r = np.linalg.svd(z @ full, full_matrices=False)
        ref = full @ r[:4].T @ r[:4]
        self.assertLess(np.linalg.norm(got - ref) / np.linalg.norm(ref), 0.001)
        self.assertLessEqual(np.linalg.matrix_rank(got), 4)
        self.assertEqual(f.error((a, b * 0), x, y), 1.0)
        with self.assertRaises(ValueError):
            f.design(x, guards * 0)

    def test_projection(self):
        import numpy as np

        x = np.arange(2 * 3072, dtype=float).reshape(2, -1)
        basis = np.vstack((np.eye(256), np.zeros((256, 256))))
        z = f.project(x, basis)
        self.assertTrue(np.array_equal(z, x[:, :2816]))
        with self.assertRaises(ValueError):
            f.project(x, basis.T)
