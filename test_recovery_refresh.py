import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import recovery_refresh as r


class Incremental(TestCase):
    def test_active_only_after_complete_records(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            now = 1234567890123456
            (root / "current.pending.json").touch()
            self.assertEqual(r.recent(root, now), "")
            item = root / "fresh.json"
            item.touch()
            os.utime(item, ns=(now, now))
            self.assertEqual(r.recent(root, now), "1-" + str(now))
            self.assertEqual(r.recent(root, now + 901 * 10**9), "")

    def test_confine_update_and_preserve_checkpoints(self):
        old = [r.START, "", "| table |", "### Other result", ""]
        before = "unrelated\n\n" + "\n".join(old) + "\n" + r.END + "\nend\n"
        revised = r.replace_section(before, old + ["| new result |"])
        self.assertEqual(revised, before.replace(r.END, "| new result |\n\n" + r.END))
        for unexpected in (
            [],
            old[:3],
            old[:1] + old[3:],
            old + [r.END],
            old + [r.START],
        ):
            self.assertRaises(ValueError, r.replace_section, before, unexpected)
        self.assertRaises(ValueError, r.replace_section, before + before, old)
