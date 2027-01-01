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

    def test_bridge_tools_reuse_inputs(self):
        m = report.actions
        ids = [1, 17, 5, 34, 35, 6566, 1058]
        self.assertEqual(m.labels([ids, ids], 1), [ids])
        with self.assertRaises(ValueError):
            m.labels([ids, [1, 17, 9, *ids[3:]]], 1)
        with self.assertRaises(ValueError):
            m.labels([ids[:-1], ids[:-1]], 1)
        program = m.program()
        self.assertIn("llama_tokenize(v,prompt.data()", program)
        self.assertIn("bridge.stage==2", program)
        self.assertIn("r[i]+=b.value*b.output[i]", program)
        self.assertNotIn("Invalid prompt token", program)
        tasks = list(m.jobs())
        self.assertEqual(tasks[1].marker, m.marker(b.PAD))
        self.assertEqual(tasks[-1].marker, m.marker(b.RESET))
        self.assertIn(tasks[1].marker, tasks[-1].requires)
        self.assertIn(b.marker(b.DEV, b.RESET), tasks[1].requires)

    def test_fresh_native_controls(self):
        width = report.width
        code = width.program()
        self.assertIn("ggml_nelements(t)-t->ne[0]", code)
        self.assertIn("t->ne[0]>=hidden", code)
        self.assertIn("r[i]+=b.value*b.output[i]", code)
        self.assertEqual(
            width.ORDER, (b.PAD, b.confirm.MIDDLE, b.confirm.t.REF, b.RESET)
        )
        jobs = list(width.jobs())
        self.assertIn(b.marker(b.FRESH, b.RESET), jobs[1].requires)
        self.assertIn(
            b.confirm.study().student().marker(b.confirm.c.RESET, b.t.DIRECT),
            jobs[1].requires,
        )
        self.assertIn(jobs[-2].marker, jobs[-1].requires)
        self.assertIn(width.marker(b.RESET), list(report.milestones()))
