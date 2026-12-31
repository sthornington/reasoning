import struct
import unittest
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_joint_sorted_report as r

t, e, tap, native = r.trial, r.e, r.tap, r.patch


class TestSort(unittest.TestCase):
    def test_solution(self):
        import numpy as np

        a = np.diag([90.0, 9.0, 0.9, 0.1])
        b = np.diag([0.1, 0.9, 9.0, 90.0])
        fits, sep = e.sort_maps(a, b)
        np.testing.assert_allclose(fits[e.HARD], np.diag([1, 1, 0, 0]))
        self.assertAlmostEqual(sep, 0.98)

        def error(m):
            keep = np.eye(4) - m
            return np.trace(keep @ a @ keep.T + m @ b @ m.T)

        self.assertLess(error(fits[e.SOFT]), error(fits[e.HARD]))
        self.assertLess(error(fits[e.HARD]), error(fits[e.HALF]))
        for k, v in e.sort_maps(7 * a, b / 11)[0].items():
            np.testing.assert_allclose(v, fits[k])
        with self.assertRaises(ValueError):
            e.sort_maps(a, a * 0)

    def test_basis_rotation(self):
        import numpy as np

        rng = np.random.default_rng(391)
        x, y, q = [rng.normal(size=(4, 4)) for _ in range(3)]
        Q, _ = np.linalg.qr(q)
        a = x @ x.T
        b = y @ y.T
        fits, _ = e.sort_maps(a, b)
        other, _ = e.sort_maps(Q @ a @ Q.T, Q @ b @ Q.T)
        for k in fits:
            np.testing.assert_allclose(Q @ fits[k] @ Q.T, other[k], atol=1e-12)

    def test_split(self):
        import numpy as np

        rng = np.random.default_rng(293)
        x = rng.normal(size=(6, 768, 14))
        x[1, :512] = 1.0
        x[1, 512:] = rng.normal(size=(256, 14))
        y = rng.normal(size=(4, 14))
        parts = e.separate(y, x)
        np.testing.assert_allclose(parts[e.START] + parts[e.BODY], y)
        np.testing.assert_allclose(parts[e.START] @ np.ones(14), y @ np.ones(14))
        np.testing.assert_allclose(parts[e.BODY] @ np.ones(14), np.zeros(4), atol=1e-13)
        z = e.scores(x, y)
        np.testing.assert_allclose(z[4, 10], y @ x[4, 10])
        self.assertEqual(e.second(z).shape, (4, 4))
        with self.assertRaises(ValueError):
            e.second(z[1:])

    def test_moment(self):
        import numpy as np

        z = np.ones((6, 30, 4))
        z[0] = 3
        np.testing.assert_allclose(e.second(z), np.full((4, 4), 5.0))
        z[1] = 2
        np.testing.assert_allclose(e.second(z), np.full((4, 4), 5.3))

    def test_holdout_does_not_change_fit(self):
        import numpy as np

        rng = np.random.default_rng(90)
        x = rng.normal(size=(6, 768, 14))
        x[1] = 1
        a, b = [rng.normal(size=(4, 14)).astype("f2") for _ in range(2)]
        u = rng.normal(size=(12, 4))
        before = e.analyze(2, a, b, u, x)
        x[:, 512:] = rng.normal(size=x[:, 512:].shape)
        after = e.analyze(2, a, b, u, x)
        for key in e.EDITS:
            np.testing.assert_equal(before[0][key], after[0][key])
        for k in e.SORT:
            self.assertEqual(before[1]["errors"][k][:2], after[1]["errors"][k][:2])
            self.assertNotEqual(before[1]["errors"][k][2:], after[1]["errors"][k][2:])


class TestPatch(unittest.TestCase):
    def sample(self):
        res = {}
        for i, v in enumerate(tap.ORDER):
            res[v] = struct.pack("<3f", float(i), 0, 1) + native.p.REC.pack(
                *([0] * 8 + [7, 1])
            )
        res[tap.ALL] = res[e.EARLY]
        res[tap.SELF] = res[tap.BACK] = res[e.HOLD]
        return res

    def test_identity(self):
        raw = self.sample()

        def check():
            return native.parse(b"".join(raw.values()), 3)

        result = check()
        self.assertEqual(result["movement"][tap.ALL], 1)
        self.assertEqual(result["movement"][tap.LATER], 4)
        for k in (tap.SELF, tap.ALL, tap.BACK):
            old = raw[k]
            raw[k] = raw[e.SOFT]
            with self.assertRaises(ValueError):
                check()
            raw[k] = old
        raw[e.START] = b""
        with self.assertRaises(ValueError):
            check()

    def test_corrupt(self):
        raw = self.sample()
        raw[e.HALF] = struct.pack("<f", float("nan")) + raw[e.HALF][4:]
        with self.assertRaises(ValueError):
            native.parse(b"".join(raw.values()), 3)
        with TemporaryDirectory() as td:
            path = Path(td) / "fake"
            path.write_bytes(b"")
            with self.assertRaises(ValueError):
                native.decode(path, e.NARROW)

    def test_prediction(self):
        self.assertTrue(r.ratio_ok([[0.1, 0.2], [1, 0.9]]))
        self.assertFalse(r.ratio_ok([[0.1, 0.1], [1, 0.9]]))
        self.assertFalse(r.ratio_ok([[0.1, 0.2], [0.8, 0.9]]))

    def test_disagreements(self):
        self.assertEqual(
            r.resolve([1, 1, 1, 1, 1, 1], [2, 2, 2, 2, 1, 1], [1, 1, 2, 3, 1, 3]),
            [4, 2, 1, 1, 1],
        )
        with self.assertRaises(ValueError):
            r.resolve([1], [], [1])

    def test_interaction(self):
        self.assertEqual(r.interaction([2, 3], [4, 5], [3, 3], [3, 5]), 0)
        self.assertEqual(r.interaction([2, 3], [4, 6], [3, 3], [3, 5]), 1)

    def test_source(self):
        for w in e.WIDTHS:
            code = tap.source(w)
            self.assertIn(f"dim = {tap.width(w)},", code)
            self.assertEqual(code.count("ggml_backend_tensor_set("), 1)
            self.assertIn("tap.condition==2 || tap.condition==4", code)
            self.assertIn("tap.condition==3 || tap.condition==4", code)
            self.assertIn("tap.condition!=6", code)
        self.assertEqual(len(tap.ORDER), 13)
        self.assertEqual(tap.ORDER[7:], tap.FILES[2:])

    def test_chain(self):
        jobs = list(chain(native.jobs(), t.jobs()))
        self.assertEqual(len(jobs), 30)
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        for j in jobs[2:]:
            self.assertIn("memory_watch.py", j.command)
        for j in jobs[4:]:
            _, w, m = j.command[-3:]
            self.assertIn(native.marker(w), j.requires)
            self.assertIn(e.DONE, j.requires)
            if "sort-reason" in j.key:
                self.assertIn(t.stage().tool_marker(w, e.RESTORE), j.requires)
                self.assertIn(t.endpoints.marker(w, e.EARLY), j.requires)
                self.assertIn(m, e.EDITS)
