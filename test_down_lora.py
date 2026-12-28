import tempfile
import unittest
from pathlib import Path

import torch

import down_lora as d


class DownTest(unittest.TestCase):
    def test_exact_placement_and_factorization(self):
        ids = torch.tensor([[5, 2, 0]])
        a = torch.randn(8, 3)
        b = torch.randn(16, 8)
        x = torch.randn(3, 6)
        aa, bb = d.padded([(a, b)], ids, 6)[0]
        self.assertFalse(aa[:, [1, 3, 4]].count_nonzero())
        self.assertTrue(torch.equal(aa[:, ids[0]], a.half()))
        self.assertTrue(
            torch.allclose(
                d.adapter(x, aa, bb),
                d.adapter(x, a.half(), b.half(), ids[0]),
                atol=1e-5,
            )
        )
        self.assertTrue(
            torch.allclose(
                d.adapter(x, aa, bb), x @ (bb.float() @ aa.float()).T * 2, atol=1e-5
            )
        )
        self.assertRaises(ValueError, d.padded, [(a, b)], torch.tensor([[0, 1, 1]]), 6)
        self.assertRaises(ValueError, d.padded, [(a, b)], torch.tensor([[0, 1, 6]]), 6)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            factors = [(torch.rand(8, 64).half(), torch.rand(128, 8).half())]
            restored = d.export(
                d.base.tensors.library(), Path(tmp) / "test.gguf", factors
            )
            for a, b in zip(restored[0], factors[0], strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_balanced_jobs(self):
        jobs = list(d.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 6)
        self.assertRaises(ValueError, d.folder, "unknown")
        self.assertEqual(d.RANK * d.fo.N * (d.HIDDEN + d.fo.BLOCK), 692224)
        self.assertEqual(d.RANK * d.fo.N * (d.HIDDEN + d.fo.WIDTH), 1384448)

    def test_partial_adapter_keeps_original_layer_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "subset.gguf"
            g = d.base.tensors.library()
            layers = [5, 10, 17, 20]
            factors = [
                (torch.full((8, 64), i).half(), torch.full((128, 8), -i).half())
                for i in layers
            ]
            saved = d.export(g, path, factors, layers=layers)
            for returned, reference in zip(saved, factors, strict=True):
                for x, y in zip(returned, reference, strict=True):
                    self.assertTrue(torch.equal(x, y))
            actual = {v.name for v in g.GGUFReader(str(path)).tensors}
            self.assertEqual(
                actual,
                {
                    f"blk.{i}.ffn_down.weight.lora_{part}"
                    for i in layers
                    for part in ("a", "b")
                },
            )
            for wrong in (
                [],
                [1],
                [-1, 1, 2, 3],
                [0, 2, 2, 5],
                [5, 1, 2, 3],
                [1, 2, 3, d.fo.N],
            ):
                self.assertRaises(ValueError, d.export, g, path, factors, layers=wrong)
