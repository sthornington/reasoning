"""Compare packed-scale inner products against fully decoded weight changes."""

import unittest

import numpy as np

import bit_tensors
import writer_geometry as g


class Geometry(unittest.TestCase):
    def test_effective_updates(self):
        gguf = bit_tensors.library()
        kind = gguf.GGMLQuantizationType.Q3_K
        rng = np.random.default_rng(21377)
        codes = rng.integers(0, 256, (4100, 110), dtype="u1")
        weights = []
        arrays = []
        for _ in range(4):
            v = codes.copy()
            v[:, 108:].view("<f2")[:, 0] = rng.uniform(-0.08, 0.08, len(v))
            arrays.append(v)
            weights.append(gguf.dequantize(v, kind).reshape(-1).astype("f8"))
        x = np.array([v - weights[0] for v in weights[1:]])
        result = g.gram(gguf, arrays, kind)
        np.testing.assert_allclose(result, x @ x.T, rtol=1e-8)
        for i, (cos, dist) in enumerate(g.summarize([result]), 1):
            self.assertAlmostEqual(
                cos, x[i] @ x[0] / np.linalg.norm(x[0]) / np.linalg.norm(x[i])
            )
            self.assertAlmostEqual(
                dist, np.linalg.norm(x[i] - x[0]) / np.linalg.norm(x[0])
            )
        arrays[2][7, 2] ^= 1
        self.assertRaises(ValueError, g.gram, gguf, arrays, kind)
