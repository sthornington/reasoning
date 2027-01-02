import io
import itertools
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import check_queue
import dense_reasoning_cpu as cpu
import dense_reasoning_drift as d
import dense_reasoning_matrix as m
import dense_reasoning_matrix_report as report


class Bits(unittest.TestCase):
    def test_five_bit_file_exceeds_old_two_gib_package_limit(self):
        data = {
            "weights": m.BYTES,
            "package": m.BYTES + 17115029,
            "parameters": m.z.TEXT,
            "peak": m.z.TEXT * 2,
            "load": 3.0,
            "model": "a" * 64,
        }
        self.assertGreater(data["package"], 2**31)
        m.check_size(data)
        for size in (m.BYTES, m.BYTES + 32 * 2**20):
            with self.assertRaises(ValueError):
                m.check_size(dict(data, package=size))

    def test_nonconvex_allocation(self):
        costs = [[9, 2, 1], [15, 30, -5], [0, 4, 8], [1, 2, -7], [9, 3, 5]]
        for budget in range(20, 31):

            def value(bits, rows=costs):
                return sum(row[bit - 4] for row, bit in zip(rows, bits, strict=True))

            layout = d.optimum(costs, budget)
            exact = min(
                value(k)
                for k in itertools.product(d.BITS, repeat=5)
                if sum(k) == budget
            )
            self.assertEqual(sum(layout), budget)
            self.assertEqual(exact, value(layout))
        with self.assertRaises(ValueError):
            d.optimum(costs, 40)

    def test_discovery_only(self):
        def sample(k):
            return [
                [
                    [
                        [float((j + bits) % 13), float((i * bits) % 17), 0]
                        for j in (i, k)
                    ]
                    for bits in d.BITS
                ]
                for i in range(d.N)
            ]

        rows = sample(123)
        layouts = d.layouts(rows)
        self.assertEqual(layouts, d.layouts(sample(4)))
        for bits in layouts.values():
            m.validate(bits, d.N)
        for j in range(3):
            self.assertCountEqual(layouts[d.SELF][j::3], layouts[d.SHUFFLE][j::3])
        combos = {k: [[0.0, 0.0, 0], [0.0, 0.0, 0]] for k in d.ARMS}
        self.assertTrue(
            report.drift({"layouts": layouts, "rows": rows, "combined": combos})
        )
        for bad in ([4, 6, 4], [5, 7, 3], [4, 6]):
            with self.assertRaises(ValueError):
                m.validate(bad, 3)

    def test_codec_disagreement_and_rollback(self):
        for bits in d.BITS:
            w = torch.randn(128, 530, dtype=torch.bfloat16).T
            original = w.clone()
            predicted = d.rounded(w.requires_grad_(), bits)
            f = io.BytesIO()
            m.c.matrix(f, w, bits, True)
            f.seek(0)
            real = torch.empty_like(w)
            m.c.matrix(f, real, bits, False)
            self.assertTrue(torch.equal(real, predicted))
            with self.assertRaises(RuntimeError), d.change(w, bits):
                self.assertTrue(torch.equal(real, w))
                raise RuntimeError("interrupted")
            self.assertTrue(torch.equal(original, w))
        self.assertEqual(m.BYTES, 2300835927)

    def test_budget_has_no_duplicate_markers(self):
        self.assertEqual(len({v.marker for v in m.jobs()}), 4)
        self.assertTrue(all(v.requires[0] == d.DONE for v in m.jobs()))
        self.assertTrue(
            all(v.command[:2] == ("env", "REASONING_SHM=3g") for v in m.jobs())
        )


class Cpu(unittest.TestCase):
    def test_native_worker(self):
        with (
            TemporaryDirectory() as dname,
            patch.object(check_queue, "ROOT", Path(dname)),
        ):
            self.assertEqual(list(check_queue.native_worker()), [])
            root = Path(dname) / "dense-reasoning/gguf"
            root.mkdir(parents=True)
            (root / "inputs.json").write_text("sealed")
            for kind in cpu.source.FORMATS:
                for panel in cpu.test.PANELS:
                    for s in cpu.b.FORMS:
                        (task,) = check_queue.native_worker()
                        self.assertEqual(task[0], "native-cpu")
                        self.assertEqual(
                            task[2], root / "cpu" / kind / panel / s / "measured.json"
                        )
                        task[2].parent.mkdir(parents=True)
                        task[2].write_text("sealed")
            self.assertEqual(list(check_queue.native_worker()), [])

    def test_guest_token_counts(self):
        class Client:
            def request(self, path, body, timeout=100):
                if path == "/detokenize":
                    return {"content": " YES"}
                self_body = body["n_predict"]
                return [
                    {
                        "index": i,
                        "stop_type": "eos" if not i else "limit",
                        "truncated": False,
                        "tokens": ([3, 2] if not i else [4] * self_body),
                        "tokens_predicted": 2 if not i else self_body,
                    }
                    for i in range(2)
                ]

        model = cpu.Engine(Client(), {"x": [1], "y": [2]})
        with patch.object(cpu.memory_watch, "available", return_value=128 * 2**30):
            self.assertEqual(
                model.generate(["x", "y"], 24), [("YES", 2, True), ("", 24, False)]
            )
            with self.assertRaises(RuntimeError):
                model.generate(["x", "y"], 23)
