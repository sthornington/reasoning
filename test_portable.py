"""Test the offline GGUF workflow without launching a model server."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import binding_portable as study
from inquiry import write
from loop_tasks import one_token, puzzles
from teacher_report import scores
from width_study import read


class PortableTests(unittest.TestCase):
    def test_sizes(self):
        data = study.buffers(
            "CUDA0 model buffer size = 125.12 MiB\nCUDA_Host output buffer size = 300.00 MiB\nCUDA0  KV buffer size = 29.1 MiB\nCUDA0 compute buffer size = 4 MiB\n"
        )
        self.assertEqual(data, {"model": 125.12, "KV": 29.1, "compute": 4})

    def test_failed_export_and_modified_weights(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(study, "LAB", Path(tmp)),
        ):
            root = Path(tmp) / "sample"
            (root / "model").mkdir(parents=True)
            header = b'{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}'
            raw = len(header).to_bytes(8, "little") + header + b"test"
            (root / "model/model.safetensors").write_bytes(raw)
            write(
                root / "export.json",
                {
                    "digest": hashlib.sha256(b"wtest").hexdigest(),
                    "parameters": 2,
                    "bytes": len(raw),
                },
            )
            with (
                patch(
                    "binding_portable.subprocess.run",
                    side_effect=RuntimeError("stopped"),
                ),
                self.assertRaises(RuntimeError),
            ):
                study.weights("sample", "BF16")
            self.assertFalse((root / "portable/BF16.json").exists())

            def convert(cmd, check):
                self.assertTrue(check)
                (cmd[-1] if cmd[0] == "./convert-core" else cmd[2]).write_bytes(
                    b"GGUFtest"
                )

            with patch(
                "binding_portable.subprocess.run", side_effect=convert
            ) as runner:
                target, meta = study.weights("sample", "Q4_K_M")
                self.assertEqual(
                    meta["bf16"], study.checksum(root / "portable/BF16.gguf")
                )
                self.assertEqual(study.weights("sample", "Q4_K_M"), (target, meta))
                self.assertEqual(runner.call_count, 2)
                target.write_bytes(b"GGUFfail")
                with self.assertRaises(RuntimeError):
                    study.weights("sample", "Q4_K_M")

    def test_no_pytorch_on_server(self):
        class Perfect:
            def generate(self, questions, budget):
                return [(pairs[q], budget, False) for _, q in questions]

        cases = puzzles("fresh")
        pairs = {q.prompt: q.answer for q in cases}
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "routes.json"
            one_token(Perfect(), "fresh", dest, cuda_peak=False)
            record = read(dest)
            self.assertIsNone(record["peak_gib"])
            self.assertFalse(record["teacher"])
            self.assertTrue(all(scores(record, cases).values()))
