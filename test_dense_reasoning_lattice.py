import unittest
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import dense_reasoning_lattice as p
import dense_reasoning_lattice_eval as e
import dense_reasoning_lattice_report as report
import dense_reasoning_matrix_repeat as repeat
import dense_reasoning_q6 as q


class IntegerProjection(unittest.TestCase):
    def test_integer_layout(self):
        rng = np.random.default_rng(121)
        data = rng.integers(0, 256, size=(13, 3, q.SIZE), dtype=np.uint8)
        data[:, :, 208:] = np.array([0, 60], dtype=np.uint8)
        values, scales = q.extract(data)
        np.testing.assert_array_equal(
            scales, data[:, :, 192:208].view(np.int8).reshape(13, -1)
        )
        np.testing.assert_array_equal(q.replace(data, values), data)
        data.fill(0)
        data[0, 0, 2] = 0x14
        data[0, 0, 130] = 0b10010011
        v, _ = q.extract(data)
        self.assertEqual(v[0, 2], 20)
        self.assertEqual(v[0, 34], -32)
        self.assertEqual(v[0, 66], -15)
        self.assertEqual(v[0, 98], 0)
        v[0, 0] = 32
        with self.assertRaises(ValueError):
            q.replace(data, v)

    def test_clipping_and_zero_scales(self):
        got = q.snap(
            np.array([[3.0, 3.0, 1.0, -3.0]]),
            np.array([[1.0, -1.0, 0.0, 1.0]]),
            np.array([[30, -31, 18, 15]], dtype=np.int8),
        )
        np.testing.assert_array_equal(got, [[31, -32, 18, 12]])

    def test_correlated_activations(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(32, 1)).astype(np.float32).repeat(4, axis=1)
        goal = np.full((11, 4), 0.41, dtype=np.float32)
        step = np.ones_like(goal)
        current = np.zeros_like(goal, dtype=np.int8)
        nearest = q.snap(goal, step, current)
        actual = q.refine(x, goal, step, current)

        def loss(v):
            return np.linalg.norm(x @ (goal - v).T)

        self.assertLess(loss(actual), loss(nearest) * 0.3)
        np.testing.assert_array_equal(actual, q.refine(x, goal, step, current))
        np.testing.assert_array_equal(current, np.zeros_like(current))
        with self.assertRaises(ValueError):
            q.refine(x[:, :-1], goal, step, current)
        with self.assertRaises(ValueError):
            q.refine(x, goal, np.full_like(goal, np.nan), current)

    def test_default_packing_matches_independent_decoder(self):
        if not p.LIB.exists():
            self.skipTest("Native Q6_K library unavailable")
        import gguf

        w = np.random.default_rng(77).normal(size=(12, 512)).astype(np.float32)
        data = q.requantize(w, p.LIB)
        original, scales = q.extract(data)

        def check(packed, codes):
            truth = gguf.quants.dequantize(
                packed.reshape(len(w), -1), gguf.GGMLQuantizationType.Q6_K
            )
            np.testing.assert_array_equal(codes * np.repeat(scales, 16, axis=1), truth)

        check(data, original)
        updated = original.copy()
        updated[:, 17::33] = 13
        check(q.replace(data, updated), updated)

    def test_file_reversal(self):
        base = b"abcde"
        delta = zlib.compress(b"\x02\x00\x01\x01\x00")
        edited = p.patch(base, delta)
        self.assertNotEqual(edited, base)
        self.assertEqual(p.patch(edited, delta), base)
        with self.assertRaises(ValueError):
            p.patch(base, zlib.compress(b"shorter"))
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            path = directory / "toy"
            path.write_bytes(b"head" + base + b"tail")
            diff = directory / "delta"
            diff.write_bytes(delta)
            verified = {
                "offset": 4,
                "source": p.digest(base),
                "edits": {p.GUIDED: {"tensor": p.digest(edited)}},
            }
            with (
                patch.object(e, "verified", return_value=verified),
                patch.object(p, "N", len(base)),
                patch.object(p, "path", return_value=diff),
            ):
                e.swap(path, p.GUIDED, False)
                self.assertEqual(path.read_bytes(), b"head" + edited + b"tail")
                with self.assertRaises(ValueError):
                    e.swap(path, p.GUIDED, False)
                e.swap(path, p.GUIDED, True)
                self.assertEqual(path.read_bytes(), b"head" + base + b"tail")

    def test_queue_and_masks(self):
        jobs = [*e.jobs(), *repeat.jobs()]
        self.assertEqual(len({k.marker for k in jobs}), 26)
        self.assertEqual(
            set(report.milestones()),
            {
                p.DONE,
                *[k.marker for k in jobs],
                *[k.marker for k in report.transfer.jobs()],
            },
        )
        self.assertIn(p.trace.DONE, p.job().requires)
        for job in e.jobs():
            self.assertIn(p.DONE, job.requires)
            self.assertEqual(job.command[:2], ("flock", ".local/gpu.lock"))
        bits = [4, 5, 6, 4, 6, 5, 5, 4, 6, 6, 4, 5, 5, 6, 4, 6, 5, 4] * 4 + [
            4,
            5,
            6,
            6,
            5,
            4,
        ]
        for seed in repeat.SEEDS:
            new = repeat.shuffled(bits, seed)
            self.assertNotEqual(new, bits)
            for i in range(3):
                self.assertCountEqual(bits[i::3], new[i::3])
