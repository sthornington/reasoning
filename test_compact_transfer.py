"""Composition, rollback, source identity and deployability checks."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

from binding_portable import native_identity
from compact_transfer import RECIPES, header, inputs, jobs, merge, model
from width_study import SEEDS


def tiny(file, width, value, other=1, blocks=None):
    data = {"__metadata__": {"format": "pt"}}
    blob = bytearray()

    def add(name, shape, val):
        start = len(blob)
        blob.extend(struct.pack("<H", val) * (shape[0] * shape[1]))
        data[f"model.layers.{i}." + name + ".weight"] = {
            "dtype": "BF16",
            "shape": shape,
            "data_offsets": [start, len(blob)],
        }

    for i, block in enumerate(blocks or [width]):
        for k in "qvo":
            add(f"self_attn.{k}_proj", [2, 2], value)
        add("self_attn.k_proj", [2, 2], other)
        for k in ("gate", "up", "down"):
            add(f"mlp.{k}_proj", [2, width] if k == "down" else [width, 2], block)
    buf = json.dumps(data).encode()
    buf += b" " * (-len(buf) % 8)
    file.write_bytes(len(buf).to_bytes(8, "little") + buf + blob)
    return native_identity(file)


class CompactTests(unittest.TestCase):
    def test_equal_byte_restoration(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b, c, d, e, f, g = (Path(folder) / x for x in "abcdefg")
            old = (tiny(a, 4, 12, blocks=[5, 6]), tiny(b, 4, 14, blocks=[7, 8]))
            expected = tiny(d, 4, 12, blocks=[7, 6])
            self.assertEqual(merge(a, b, c, old, 2, restore=[1]), expected)
            self.assertEqual(c.read_bytes(), d.read_bytes())
            self.assertEqual(c.stat().st_size, b.stat().st_size)
            for dest, sites in [(e, [2]), (f, [0, 0])]:
                with self.assertRaises(ValueError):
                    merge(a, b, dest, old, 2, restore=sites)
            old = (tiny(a, 8, 12, blocks=[5, 6]), old[1])
            with self.assertRaisesRegex(ValueError, "budget"):
                merge(a, b, g, old, 2, restore=[0])

    def test_exact_factorization(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b, target, expected = (Path(folder) / x for x in "abcd")
            old = (tiny(a, 8, 12), tiny(b, 4, 14))
            self.assertEqual(merge(a, b, target, old, 1), tiny(expected, 4, 12))
            self.assertEqual(target.read_bytes(), expected.read_bytes())
            self.assertEqual((native_identity(a), native_identity(b)), old)
            with self.assertRaises(ValueError):
                merge(a, b, b, old, 1)

    def test_incompatible_weights_and_bad_header_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b, c, d = (Path(folder) / x for x in "abcd")
            pair = (tiny(a, 8, 12), tiny(b, 4, 14, other=2))
            with self.assertRaises(ValueError):
                merge(a, b, c, pair, 1)
            tiny(b, 4, 14)
            with self.assertRaises(ValueError):
                merge(a, b, d, pair, 1)
            a.write_bytes(a.read_bytes()[:-2])
            with a.open("rb") as f, self.assertRaises(ValueError):
                header(f)

    def test_campaign_controls(self):
        from campaign import plan
        from dispatch_portable import jobs as deploy
        from policy_public import models

        planned = list(plan())
        self.assertEqual(len(planned), len({j.marker for j in planned}))
        for seed in SEEDS:
            for job in jobs(seed, RECIPES):
                self.assertIn(job, planned)
            for arm in RECIPES:
                self.assertIn(model(seed, arm), models(seed))
            self.assertEqual(inputs(seed, "thin")[0], inputs(seed, "joint")[0])
            self.assertEqual(inputs(seed, "thin")[0], inputs(seed, "null")[0])
            self.assertNotEqual(inputs(seed, "thin")[1], inputs(seed, "null")[1])
            self.assertEqual(inputs(seed, "joint")[1], inputs(seed, "reader")[1])
        for arm in ("joint", "thin"):
            name = model(SEEDS[0], arm)
            runs = list(deploy(names=(name,)))
            for job in runs:
                self.assertIn(job, planned)
                if job.command[-1] != "BF16":
                    self.assertIn(runs[0].marker, job.requires)
