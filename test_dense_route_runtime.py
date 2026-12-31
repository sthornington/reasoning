import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import dense_route_graph as graph
import dense_route_runtime_report as r

u = r.u
c = u.cuda


class Runtime(unittest.TestCase):
    def test_uncached(self):
        selection = graph.indices(480)
        self.assertEqual(len(selection), 10)
        with patch.object(u, "observed", return_value=[121, 121]):
            self.assertTrue(graph.summary("test", 10)["covered"])
        with patch.object(u, "observed", return_value=[6, 91]):
            self.assertFalse(graph.summary("test", 10)["covered"])
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "test", Path(tmp) / "ref"
            b.write_bytes(bytes(u.t.STRIDE * 480))
            a.write_bytes(bytes(u.t.STRIDE * 11))
            self.assertEqual(graph.compare(a, b, selection), 0)
            with a.open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"1")
            self.assertEqual(graph.compare(a, b, selection), 1)
            a.write_bytes(b"")
            with self.assertRaises(ValueError):
                graph.compare(a, b, selection)

    def test_paired(self):
        def step(fit, weak):
            rec = {u.v.FIT: (fit, 0), u.t.WEAK: (weak, 0)}
            return [rec] * len(u.t.FINAL), {}

        before = [step(4, 1)] * 4
        after = [step(8, 0.99), step(2, 0.24), step(2, 0.25), step(2, 0.01)]
        meta = [("logic", i // 2, ("direct", "open")[i % 2], -1) for i in range(4)]
        self.assertEqual(
            next(r.r.paired(meta, before, after)), ("logic", "F8", 2, 1, 2, 2)
        )
        with self.assertRaises(ValueError):
            list(r.r.paired(meta[:-1], before[:-1], after[:-1]))
        with self.assertRaises(ValueError):
            list(r.r.paired(meta[:2] * 2, before, after))

    def test_sites(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "dispatch"
            f.write_text(
                "other messages\n"
                + "".join(c.TAGS + k + "\n" for k in sorted(c.e.SITES))
            )
            self.assertEqual(u.observed(f), [1, 1])
            f.write_text(f.read_text() + c.TAGS + "blk.2.ffn_down.weight\n")
            with self.assertRaises(ValueError):
                u.observed(f)
            f.write_text(c.TAGS + "blk.3.ffn_down.weight\n")
            with self.assertRaises(ValueError):
                u.observed(f)

    def test_isolation(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "test.cu"
            with patch.object(c, "SOURCE", f):
                f.write_text(
                    "static bool ggml_cuda_mul_mat_cublas(\n    // if the GEMM writes another type than dst\n    // tiny inner dimension"
                )
                body = c.source()
                self.assertIn("GGML_TYPE_F32", body)
                self.assertIn("blk.3.attn_k.weight", body)
                self.assertNotIn("blk.9.attn_k.weight", body)
                self.assertNotIn("GGML_TYPE_F32", f.read_text())
                f.write_text("different layout")
                with self.assertRaises(ValueError):
                    c.source()

    def test_prerequisites(self):
        build, *trials = u.jobs()
        self.assertNotEqual(
            c.LIB.resolve(), (c.CMAKE / "bin/libggml-cuda.so.1").resolve()
        )
        for task in trials:
            w = task.command[-1]
            self.assertIn(build.marker, task.requires)
            self.assertIn(u.s.marker(w), task.requires)
            self.assertIn(u.t.marker(w, u.s.GROUP), task.requires)
            self.assertNotEqual(task.marker, u.s.marker(w))
