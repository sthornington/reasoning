import hashlib
import tempfile
import unittest
from pathlib import Path

import verb_payload as v


class Packet(unittest.TestCase):
    def test_unordered_rows_and_verification_without_second_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "original"
            edited = root / "edited"
            src.write_bytes(b"abc00112233z")
            edited.write_bytes(b"abc00AA22BBz")
            cfg = {
                "bytes": 12,
                "offset": 3,
                "stride": 2,
                "rows": [3, 1],
                "models": [
                    hashlib.sha256(p.read_bytes()).hexdigest() for p in (src, edited)
                ],
            }
            self.assertEqual(v.export(root, src, edited, cfg), b"3311BBAA")
            edited.unlink()
            patch = v.path(root, cfg).read_bytes()
            self.assertEqual(patch, b"BBAA")
            self.assertEqual(v.packet(src, patch, cfg), b"3311BBAA")
            for bad in [b"AA", b"AABB", b"BBCD", b"33AA"]:
                self.assertRaises(ValueError, v.packet, src, bad, cfg)
            self.assertRaises(ValueError, v.packet, src, patch, {**cfg, "rows": [1, 1]})
            src.write_bytes(src.read_bytes() + b"b")
            self.assertRaises(ValueError, v.packet, src, patch, cfg)
            src.write_bytes(b"abc00112233x")
            self.assertRaises(ValueError, v.packet, src, patch, cfg)
