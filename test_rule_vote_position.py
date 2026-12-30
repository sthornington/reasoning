import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import rule_vote_position as p


class Position(TestCase):
    def test_same_question_only_and_complete_controls(self):
        for name in ("last", "prefix"):
            plan = p.order(name)
            self.assertEqual(
                [(i, j) for i, j in plan if j >= 0], [(n, n) for n in range(864)]
            )
            self.assertEqual([i for i, j in plan if j == -1], list(range(17, 864, 36)))
            self.assertEqual([i for i, j in plan if j == -2], list(range(17, 864, 36)))
        self.assertRaises(ValueError, p.order, "broken")
        self.assertIn(p.prepare_job().marker, p.job().requires)

    def test_replay_rejects_different_recipient_and_bad_reset(self):
        import struct

        class Short:
            size = 4

        stats = struct.Struct("4f")
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(p.f, "VECTOR", Short),
            patch.object(p.f, "CAPTURE", stats),
            patch.object(p, "STRIDE", 20),
        ):
            files = {name: Path(d) / name for name in p.STAGES}
            for name, path in files.items():
                old = name in ("base", "last")
                records = []
                for i, j in p.order(name):
                    sign = 1.0 if old else -1.0
                    if j >= 0:
                        sign = -sign
                    records.append(
                        struct.pack("I", i + int(old))
                        + stats.pack(sign, 0.0, 110.0, -1.5)
                    )
                path.write_bytes(b"".join(records))
            trial = p.replay(files)
            self.assertEqual(trial["controls"], 96)
            self.assertEqual(trial["scores"]["full"], trial["scores"]["last"])
            self.assertEqual(trial["scores"]["base"], trial["scores"]["prefix"])
            raw = files["last"].read_bytes()
            for idx in (24 * 20, -1):
                corrupt = bytearray(raw)
                corrupt[idx] ^= 1
                files["last"].write_bytes(corrupt)
                self.assertRaises(ValueError, p.replay, files)
            files["last"].write_bytes(raw[:-1])
            self.assertRaises(ValueError, p.replay, files)
