"""Cross-check the linear estimate, same-width selection and separate decision criteria."""

from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import dense_scale_carry_report as report

evaluation = report.evaluation
linear = evaluation.linear
native = evaluation.native


class CarryTests(TestCase):
    def test_normalization(self):
        import numpy as np

        rng = np.random.default_rng(3234)
        state = rng.normal(size=(9, 53))
        gain = rng.normal(size=53)
        writes = rng.normal(size=(7, *state.shape))
        eps = 0.11
        scale, dual = linear.derivative(state, gain, eps)
        got = linear.project(writes, state, scale, dual)
        h = 1e-5
        diff = (
            evaluation.normalized(state + h * writes, gain, eps)
            - evaluation.normalized(state - h * writes, gain, eps)
        ) / (2 * h)
        np.testing.assert_allclose(got, diff, atol=2e-9)
        self.assertRaises(ValueError, linear.derivative, state, gain, 0)
        self.assertRaises(
            ValueError, linear.project, writes[:, :, :-1], state, scale, dual
        )

    def test_control_matrices(self):
        import numpy as np

        rng = np.random.default_rng(998)
        x = rng.normal(size=(2, 6, 12, 14, 19)).astype("f")
        y = rng.normal(size=(2, 6, 14, 19)).astype("f")
        x[:, :2, :, 1::2] = x[:, :2, :, ::2]
        y[:, :2, 1::2] = y[:, :2, ::2]
        mask = rng.random((3, 4)) > 0.6
        obj = linear.objectives(x, y, 3)
        group = np.arange(12) // 4
        within = group[:, None] == group
        for k in ("block", "signs"):
            np.testing.assert_array_equal(obj[k][within], obj["carry"][within])
            self.assertFalse(np.array_equal(obj[k], obj["carry"]))
        self.assertFalse(obj["block"][~within].any())
        cells = linear.measure(x, y, {"m": mask})["m"]
        self.assertAlmostEqual(
            mean(linear.profile(cells)), linear.score(obj["carry"], mask), places=5
        )
        self.assertAlmostEqual(
            mean(cells[8:10] + cells[18:]), linear.score(obj["last"], mask), places=5
        )
        total = x[:, :, mask.ravel()].sum(axis=2)
        np.testing.assert_allclose(
            cells, evaluation.differences(y + total, y), rtol=1e-6
        )
        y[1, 1, 1, 2] += 1
        self.assertRaises(ValueError, linear.objectives, x, y, 3)
        self.assertRaises(ValueError, linear.profile, cells[1:])

    def test_swaps(self):
        import numpy as np

        rng = np.random.default_rng(651)
        mask = np.array([[1, 0, 1, 0], [1, 0, 0, 0], [0, 1, 1, 1]], dtype=bool)
        z = rng.normal(size=(12, 17))
        cost = z @ z.T

        def brute(v):
            moves = []
            for k, i in np.argwhere(v):
                for q in np.flatnonzero(~v[k]):
                    u = v.copy()
                    u[k, i], u[k, q] = False, True
                    moves.append(
                        (linear.score(cost, u) - linear.score(cost, v), k, i, q)
                    )
            return min(moves)

        final, history = linear.optimize(cost, mask)
        self.assertGreater(history[0], history[1])
        np.testing.assert_array_equal(final.sum(axis=1), mask.sum(axis=1))
        for v in (mask, final):
            np.testing.assert_allclose(linear.best(cost, v), brute(v), atol=1e-10)
        self.assertGreaterEqual(brute(final)[0], -1e-10)
        self.assertRaises(ValueError, linear.optimize, cost, mask.astype(int))
        cost[0, 3] += 0.5
        self.assertRaises(ValueError, linear.optimize, cost, mask)

    def test_native_input_check(self):
        with (
            TemporaryDirectory() as root,
            patch.object(native.z, "blocks", return_value=[(0, 36), (36, 64)]),
            patch.object(native.z, "STEPS", 2),
            patch.object(native.z, "WIDTH", 3),
        ):
            a, b = (Path(root) / m for m in ("a", "b"))
            a.write_bytes(bytes(100))
            b.write_bytes(bytes(35) + b"B" + bytes(64))
            native.common(a, b)
            b.write_bytes(bytes(36) + b"B" + bytes(63))
            self.assertRaises(ValueError, native.common, a, b)
            b.write_bytes(bytes(48))
            self.assertRaises(ValueError, native.common, a, b)

    def test_decision_gate(self):
        actual = {"carry7": [0.2] * 20, "block7": [0.3] * 20, "signs7": [0.4] * 20}
        h = {"carry7": (23, 5), "joint7": (23, 4), "block7": (22, 5), "signs7": (20, 5)}
        tools = {"carry7": (9, 11), "joint7": (9, 11), "last7": (8, 12)}
        self.assertTrue(report.passed(7, actual, [h, h], tools))
        self.assertRaises(ValueError, report.passed, 7, actual, [h], tools)
        for key, change in (
            ("carry7", (22, 5)),
            ("block7", (23, 6)),
            ("signs7", (12, 7)),
        ):
            self.assertFalse(report.passed(7, actual, [h, h | {key: change}], tools))
        for pair in [(9, 10), (8, 15)]:
            self.assertFalse(report.passed(7, actual, [h, h], tools | {"carry7": pair}))
        self.assertFalse(report.passed(7, actual, [h, h], tools | {"last7": (9, 9)}))
        self.assertFalse(
            report.passed(7, actual | {"block7": [0.2] * 20}, [h, h], tools)
        )

    def test_dependencies(self):
        pack = list(native.pack.jobs())
        replay = list(native.jobs())
        jobs = list(report.trial.jobs())
        self.assertEqual(len(jobs), 45)
        self.assertEqual(len({w.marker for w in jobs}), len(jobs))
        self.assertTrue(all(evaluation.READY in w.requires for w in jobs))
        self.assertTrue(all(pack[-1].marker in w.requires for w in replay[1:]))
        self.assertEqual(tuple(w.marker for w in replay[1:]), evaluation.job().requires)
        self.assertEqual(set(native.ORDER[1:-1]), set(native.s.ALL))
        self.assertEqual(len(native.ORDER), 12)
        self.assertIn("mp.n_gpu_layers = 99;", native.source())
