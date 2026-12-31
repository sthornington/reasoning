import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numerical_refresh as r


class LocalRefresh(unittest.TestCase):
    def test_section(self):
        initial = "prefix\n### First\n\n| A |\n|---|\n| 1 |\n\n### Next\nrest"
        update = ["### First", "", "| A |", "|---|", "| 1 |", "| 2 |", ""]
        out = r.replace(initial, update, "### First", "### Next")
        self.assertEqual(out, initial.replace("| 1 |", "| 1 |\n| 2 |"))
        for bad in (update[:4], update + ["### New"], [*update[:-1], "| x | y |"]):
            with self.assertRaises(ValueError):
                r.replace(initial, bad, "### First", "### Next")
        with self.assertRaises(ValueError):
            r.replace(
                initial.replace("### Next", "### Mid\n### Next"),
                update,
                "### First",
                "### Next",
            )

    def test_recent(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "partial.pending").touch()
            self.assertFalse(r.recent(path, 1))
            result = path / "record.json"
            result.touch()
            now = result.stat().st_mtime_ns
            self.assertTrue(r.recent(path, now))
            self.assertFalse(r.recent(path, now + 1900 * 10**9))
