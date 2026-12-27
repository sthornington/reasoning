import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bit_calibrate as b


class ImportanceTests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(b.inputs()), 32)
        self.assertEqual(len(b.inventory()), 182)
        self.assertEqual(b.inventory()["blk.25.ffn_down.weight"], 9216)
        self.assertEqual(b.inventory()["blk.22.attn_output.weight"], 4096)

    @patch("bit_calibrate.inventory", return_value={"a": 8, "b": 8})
    def test_legacy_layout_and_shuffle(self, _):
        values = {"a": list(range(8)), "b": list(range(10, 18))}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.dat"

            def one(shuffle):
                b.save(p, values, shuffle)
                data = p.read_bytes()
                self.assertEqual(struct.unpack_from("<i", data)[0], 2)
                result = []
                for (size, label, count, width, *f), k in zip(
                    struct.iter_unpack("<i1sii8f", data[4:]), values, strict=True
                ):
                    self.assertEqual((size, label, count, width), (1, k.encode(), 1, 8))
                    self.assertEqual(sorted(f), values[k])
                    result.append(f)
                return result

            self.assertEqual(one(False), list(values.values()))
            scrambled = one(True)
            self.assertEqual(scrambled, one(True))
            self.assertNotEqual(scrambled[0], values["a"])
            self.assertNotEqual(scrambled[0], [v - 10 for v in scrambled[1]])
            for bad in ([], [0] * 8, [float("nan")] * 8, [-1] * 8, [float("inf")] * 8):
                with self.assertRaises(ValueError):
                    b.save(p, {**values, "a": bad}, False)
