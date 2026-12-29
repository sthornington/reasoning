import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import recovery_refresh as r


class Incremental(TestCase):
    def test_intact_trials_preserve_prior_section_unless_an_earlier_run_changed(self):
        active = r.recovery.rule_anchor_report
        title = "### Later section"
        prefix = [r.START, "| verified |"]
        previous = "\n".join([*prefix, title, r.END])
        with (
            patch.object(active.anchor, "DONE"),
            patch.object(active, "intact", return_value=[title, "| new |"]),
            patch.object(r.recovery.rule_transfer_work, "report", return_value=[]),
            patch.object(r.recovery, "report", return_value=["full"]),
        ):
            records = {active.anchor.ROOT / "new.json": 2}
            self.assertEqual(
                r.generate(previous, records, 1), [*prefix, title, "| new |"]
            )
            records[Path("old.json")] = 2
            self.assertEqual(r.generate(previous, records, 1), ["full"])

    def test_late_arrival_cannot_update_only_some_tables(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "reports").mkdir()
            target = root / "reports" / "cognition.md"
            previous = r.START + "\n\n" + r.END + "\n"
            target.write_text(previous)

            def generate():
                (root / "new.json").write_text("{}")
                return [r.START, "Partial update"]

            with (
                patch.object(r.recovery.m, "ROOT", root),
                patch.object(r.recovery, "report", side_effect=generate),
            ):
                self.assertRaises(SystemExit, r.refresh, root)
            self.assertEqual(target.read_text(), previous)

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
