"""Verify the correspondence of the native and portable training controls."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import matched_width as width
import reasoning_guard as guard
from binding_portable import native_identity
from reasoning_guard_report import transition
from reserved_replay import variants


class WidthTests(unittest.TestCase):
    def test_fingerprints(self):
        table = {
            "model.x.weight": {"data_offsets": [0, 4], "dtype": "BF16"},
            "model.y.weight": {"data_offsets": [4, 6], "dtype": "BF16"},
        }
        header = json.dumps(table).encode()
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "example"
            data = len(header).to_bytes(8, "little") + header + b"abcdef"
            p.write_bytes(data)
            expected = hashlib.sha256(b"x.weightabcdy.weightef").hexdigest()
            self.assertEqual(width.identities(p), ((3, expected), native_identity(p)))
            for content in (data[:-1], data + b"s", b""):
                p.write_bytes(content)
                with self.assertRaises(ValueError):
                    width.identities(p)

    def test_jobs_and_reserved_answers(self):
        jobs = {j.key: j for j in width.jobs()}
        for role in ("core", "wide"):
            self.assertIn(role, guard.ORIGINALS)
            self.assertIn(width.name(role), variants())
            for mode in guard.MODES:
                self.assertIn(
                    jobs["matched-prepare-" + role].marker,
                    jobs["matched-" + role + "-" + mode].requires,
                )

    def test_timeouts_are_paired_by_question(self):
        def record(ids, correct, cut):
            return {
                "rows": [
                    {"uid": i, "done": i not in cut, "correct": i in correct}
                    for i in ids
                ]
            }

        a = record("abcd", "ab", "c")
        b = record("dcba", "cd", "b")
        self.assertEqual(transition(a, b), (2, 1, 2, 1))
        with self.assertRaises(ValueError):
            transition(a, record("aaa", "a", ""))
