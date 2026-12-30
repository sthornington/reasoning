import unittest
from types import SimpleNamespace
from unittest.mock import patch

import dense_interior as t


class Interior(unittest.TestCase):
    def test_new_corners(self):
        import random

        for split in t.SPLITS:
            rng = random.Random(t.SEED + 5)
            for d in t.c.DOMAINS:
                for j in range(20):
                    qs = t.group(d, split, rng, j)
                    self.assertEqual(len({q.prompt for q in qs}), 4)
                    a, b, c, d0 = [q.yes for q in qs]
                    self.assertNotEqual(a, b)
                    self.assertEqual((c, d0), (a, b) if split == t.NULL else (b, a))

    def test_orthogonal_parts(self):
        import numpy as np

        rng = np.random.default_rng(182)
        h = rng.normal(size=(128, 48))
        axis = rng.normal(size=48)
        b, share = t.learn(h, axis)
        self.assertTrue(0 < share < 1)
        x = rng.normal(size=(16, 48))
        z = t.parts(x, b)
        np.testing.assert_allclose(z[t.CORE] @ axis, 0, atol=1e-10)
        np.testing.assert_allclose(z[t.WHOLE], z[t.CORE] + z[t.AXIS] + z[t.REST])
        np.testing.assert_allclose(t.joint(x - z[t.WHOLE]), 0, atol=1e-12)
        np.testing.assert_allclose(t.joint(x - z[t.CORE]) @ b[2:].T, 0, atol=1e-12)
        for a, r in ((t.CORE, t.RANDOM), (t.SOLO, t.PLACEBO)):
            np.testing.assert_allclose(
                np.linalg.norm(z[a], axis=1), np.linalg.norm(z[r], axis=1)
            )
        y = x.copy()
        y[1:] += rng.normal(size=y[1:].shape)
        np.testing.assert_allclose(z[t.SOLO][0], t.parts(y, b)[t.SOLO][0])
        self.assertFalse(np.allclose(z[t.CORE][0], t.parts(y, b)[t.CORE][0]))
        with self.assertRaises(ValueError):
            t.learn(np.zeros_like(h), axis)

    def test_subtraction_closes_on_failed_generation(self):
        import numpy as np

        calls = []

        def rpc(method, args=None):
            calls.append(method)
            if args:
                self.assertEqual(args[1], 65)
                np.testing.assert_array_equal(
                    np.frombuffer(args[2], dtype="<f4"), -np.ones(t.s.D)
                )
                return [True]
            return [b""]

        engine = SimpleNamespace(model=SimpleNamespace(collective_rpc=rpc))
        with (
            patch.object(t.s, "measure", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            t.subtract(engine, [[3]], np.ones((1, t.s.D)))
        self.assertEqual(
            calls, ["begin_residual_measurement", "finish_residual_measurement"]
        )

    def test_validation(self):
        v = {k: [1.0, -1.0] for k in t.ORDER}
        e = {k: 1.0 for k in t.ARMS}
        e[t.WHOLE] = 3.0
        data = {
            "runs": [v, v.copy()],
            "inputs": "ok",
            "energy": [e, e.copy()],
            "seconds": 1,
        }
        t.validate(data, 2)
        data["energy"][1][t.RANDOM] = 1.1
        with self.assertRaises(ValueError):
            t.validate(data, 2)
        data["energy"][1] = e
        data["runs"][1].pop(t.SOLO)
        with self.assertRaises(ValueError):
            t.validate(data, 2)
