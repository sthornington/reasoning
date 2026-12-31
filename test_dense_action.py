"""Check the teacher split, the usable information in each edit and the real controls."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import dense_action_report as report

tr, f = report.tr, report.f
ac = f.ac
z = report.split.f


class Design(unittest.TestCase):
    def test_disjoint_recovery_and_loss(self):
        correct = ("YES", True, True)
        wrong = [
            (None, False, False),
            ("NO", False, True),
            ("YES", True, False),
            ("NO", False, False),
        ]
        a = wrong + [correct] * 5
        b = [correct] * 4 + wrong + [correct]
        self.assertEqual(report.switches(a, b), (6, 1, 1, 1, 1, 1, 1, 1, 1))
        self.assertEqual(report.switches(a[:4], b[:4]), (3, 1, 1, 1, 1, 0, 0, 0, 0))
        with self.assertRaises(ValueError):
            report.switches(a, b[:-1])

    def test_teacher_citation_separate(self):
        ids = [57445, 14089, 3, 4, *range(10, 20), 2]
        self.assertEqual(
            ac.labels("YES 386 7.4", ids), [57445, 3, 13, 18, 16, 3, 17, 4, 14, 2]
        )
        self.assertEqual(
            ac.labels("NO 386 7.4", ids)[1:], ac.labels("YES 386 7.4", ids)[1:]
        )
        self.assertEqual(ac.labels("-", ids), [-1])
        inputs = [[i] for i in range(ac.d.COUNT)]
        with (
            patch.object(ac.d, "prompts", return_value=inputs),
            patch.object(ac, "responses", return_value=[("386", "7.4")] * ac.d.TRAIN),
        ):
            rows = list(ac.requests())
        self.assertEqual(len(rows), 416)
        self.assertEqual(sum(len(ac.labels(txt, ids)) for _, txt in rows), ac.N)
        self.assertEqual(rows[0], ([0], "YES 386 7.4"))
        self.assertEqual(rows[1], ([0], "NO 386 7.4"))
        self.assertTrue(all(t == "-" for _, t in rows[-ac.d.GUARD :]))

    def test_observer(self):
        _, body, src = ac.sources(2816, 123456)
        self.assertIn("==123456ULL", body)
        self.assertIn("idx,j>=tap.n-int(tap.feature.size()/FF)", body)
        self.assertIn("llama_get_logits_ith(net.ctx,j-take)", src)
        self.assertIn("int FF=2816;", src)
        self.assertIn("scores==eval()", src)

    def test_leave_out_whole_exhibit(self):
        keys = {(i, k) for i in range(12) for k in range(3)}
        self.assertEqual(len(report.part(keys, True)), 12)
        self.assertFalse(report.part(keys, True) & report.part(keys, False))
        self.assertEqual(report.drop_one({(8, 1), (8, 2)}, set()), 0)
        self.assertEqual(report.drop_one({(8, 1), (8, 2), (9, 0)}, {(10, 2)}), 0)
        self.assertEqual(report.drop_one(report.part(keys, True), set()), 9)

    def test_queue(self):
        work = [*ac.jobs(), *f.jobs(), *z.jobs()]
        for module in (tr, report.split):
            for panel in tr.t.PANELS:
                work.extend(module.jobs(panel))
        for suite in (report.broad, report.second):
            work.extend(suite.jobs())
        future = {j.marker for j in work}
        self.assertEqual(len(future), 165)
        for j in work:
            self.assertTrue(future.isdisjoint(j.requires))
            future.remove(j.marker)
        by_marker = {j.marker: set(j.requires) for j in work}
        for k in ac.FILES:
            for run in (tr, report.split):
                for panel in tr.t.PANELS:
                    restore = by_marker[run.marker(k, run.f.RESET, panel)]
                    self.assertTrue(
                        {run.marker(k, rule, panel) for rule in run.f.ARMS[:-1]}
                        <= restore
                    )


@unittest.skipUnless(find_spec("numpy"), "Study image supplies NumPy")
class Fitting(unittest.TestCase):
    def setUp(self):
        self.rows = [
            [0, 0, 22, 8, 3, 8, 7, 5, 5, 1, 0],
            [0, 1, 22, 2, 2, 3, 5, 4, 1, 0, 5],
        ]
        self.keys = dict(zip(f.prior.FIXED, ([1], [-1], [-1]), strict=True))

    def test_targets(self):
        import numpy as np

        y = f.targets([8, 6, 2], self.rows, self.keys)
        np.testing.assert_array_equal(y[0, :, 0], [5, 5, 0, 0])
        np.testing.assert_array_equal(y[0, :, 1], [0, 0, 9, 9])
        np.testing.assert_array_equal(y[1, :, 2], [2, 0, 2, 2])
        split = z.targets(self.rows, self.keys)
        np.testing.assert_array_equal(split[0, 0], split[0, 1] + split[0, 2])
        np.testing.assert_array_equal(split[0, 0] + [5, 1], [10, 7])
        np.testing.assert_array_equal(split[0, 3] + [5, 1], [7, 10])
        self.assertTrue((split[1] == 0).all())

    def test_guards_are_in_the_nullspace(self):
        import numpy as np

        rng = np.random.default_rng(33133)
        x = rng.normal(size=(20, 11))
        guard = rng.normal(size=(2, 11))
        y = rng.normal(size=(20, 4, 2))
        w = f.fit(x, guard, y)
        np.testing.assert_allclose(guard @ w.reshape(11, -1), 0, atol=1e-9)
        with self.assertRaises(ValueError):
            f.fit(x[:19], guard, y)

    def test_roundtrip_and_split(self):
        import numpy as np

        rng = np.random.default_rng(911)
        a = rng.normal(size=(4, 9)).astype("<f2").astype(float)
        b = rng.normal(size=(17, 4)).astype("<f2").astype(float)
        head = rng.normal(size=(3, 17))
        dual = np.linalg.pinv(head)
        w = rng.normal(size=(9, 3))
        first, second = f.factors(a, b, w, dual)
        actual = second.astype(float) @ first.astype(float) * (8 / f.RANK) - 2 * b @ a
        np.testing.assert_allclose(head @ actual, w.T, atol=0.004)
        na, nb = z.replace(first, second, -w[:, :2], dual[:, :2])
        np.testing.assert_array_equal(na[6:], first[6:])
        np.testing.assert_array_equal(nb[:, 6:], second[:, 6:])
        check = nb.astype(float) @ na.astype(float) * (8 / f.RANK) - 2 * b @ a
        np.testing.assert_allclose(head @ check, w.T * [[-1], [-1], [1]], atol=0.004)
        a0, b0 = f.factors(a, b, None, dual)
        np.testing.assert_array_equal(
            b0.astype(float) @ a0.astype(float) * (8 / f.RANK), 2 * b @ a
        )
