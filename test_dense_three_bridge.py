import struct
import unittest
from types import SimpleNamespace

import dense_three_bridge_report as report

b = report.b


def entry(ids, text):
    return (
        b.HEADER.pack(len(ids), len(text)) + struct.pack(f"<{len(ids)}i", *ids) + text
    )


class IndependentBridge(unittest.TestCase):
    def test_single_direction(self):
        import numpy as np

        x = np.arange(6, dtype=float)
        sign = np.array([1, 1, -1, -1])
        center = np.ones((6, 4))
        delta = np.outer(x, sign) * 4
        output, error = b.compress(center + delta, center - delta)
        self.assertTrue(np.array_equal(output, x))
        self.assertEqual(error, 0)
        delta[:, 0] = 0
        with self.assertRaises(ValueError):
            b.compress(center + delta, center - delta)
        with self.assertRaises(ValueError):
            b.compress(center, center)
        self.assertEqual(b.VECTOR.size, 11280)

    def test_private_records_and_repeats(self):
        item = entry([57445, 2], b"YES")
        cost = b.STATS.pack(1.75, 2048)
        result, sec, rss = b.parse(item * 2 + cost, 1)
        self.assertEqual((sec, rss), (1.75, 2))
        self.assertEqual(
            report.decode([SimpleNamespace(uid="a")], result),
            [["a", "YES", 2, True, b.t.DIRECT]],
        )
        bad = entry([2, 2], b"")
        for blob in (
            item + entry([1, 2], b"") + cost,
            bad * 2 + cost,
            entry([3], b"") * 2 + cost,
            item * 2 + b"000" + cost,
        ):
            with self.assertRaises((ValueError, struct.error)):
                b.parse(blob, 1)
        cutoff = entry([3] * 24, b"incomplete")
        record = b.parse(cutoff * 2 + cost, 1)[0]
        self.assertEqual(
            report.decode([SimpleNamespace(uid="b")], record)[0][1:4], ["", 24, False]
        )

    def test_control_lineage(self):
        dev = list(b.jobs(b.DEV))
        new = list(b.jobs(b.FRESH))
        self.assertEqual(dev[0].marker, b.BUILD)
        self.assertEqual(dev[1].marker, b.READY)
        self.assertIn(dev[-1].marker, new[0].requires)
        self.assertIn(b.confirm.SEAL, new[0].requires)
        self.assertIn(dev[2].marker, dev[-1].requires)
        self.assertIn(new[0].marker, new[-1].requires)
        self.assertEqual(b.vector(b.PAD), b.vector(b.RESET))
        self.assertEqual(b.vector(b.PAD), b.vector(b.MID))
        self.assertIn("ffn_swiglu-13", b.CPP.read_text())
        self.assertIn("l_out-25", b.CPP.read_text())
        self.assertNotIn("57445", b.CPP.read_text())

    def test_count_repeated_buffer_reservation_once(self):
        data = "\n".join(
            f"runtime: {d} {k} buffer size = {v}.00 MiB"
            for d, k, v in (
                ("CUDA0", "model", 20),
                ("CUDA0", "KV", 4),
                ("CUDA0", "compute", 6),
                ("CUDA0", "compute", 6),
                ("CUDA0", "LoRA", 2),
                ("CPU_Mapped", "model", 4),
                ("CUDA_Host", "output", 1),
                ("CUDA_Host", "compute", 2),
            )
        )
        self.assertEqual(report.memory(data), (32, 39))
        with self.assertRaises(ValueError):
            report.memory("")
