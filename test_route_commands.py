import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import route_commands as c


class CommandChecks(unittest.TestCase):
    def test_exact_replay_and_one_change_at_a_time(self):
        items = c.prompts()
        self.assertEqual(len(items), 192)
        for i, q in enumerate(c.cases()):
            entries = [t for t in items if t.uid == q["uid"]]
            self.assertEqual(len(entries), 8)
            for card in (False, True):
                block = {p.condition: p for p in entries if p.card == card}
                original = block["Original", True]
                self.assertEqual(original.system, c.SYSTEM)
                history = c.CARDS[i // 2] + "\n" if card else ""
                self.assertEqual(
                    original.user, q["q"] + "\n" + history + "Next action?"
                )
                self.assertEqual({v.user for v in block.values()}, {original.user})
                self.assertEqual(
                    {v.gold for v in block.values()},
                    {("WEB " + q["month"]) if card else ("FACT " + q["name"])},
                )
                for title in c.FORMS:
                    self.assertEqual(
                        block[title, True].system.replace(c.SAMPLE, ""),
                        block[title, False].system,
                    )

    def test_unknown_fields_do_not_count_as_a_success(self):
        p = c.prompts()[0]
        for text, k in (
            ("FACT", "missing"),
            (p.gold, "exact"),
            (p.gold + " extra", "extra"),
            ("FACT ?", "operand"),
            ("WEB ?", "other"),
        ):
            self.assertEqual(c.classify(p, text, True), k)
            self.assertEqual(c.classify(p, text, False), "cut")

    def test_pairing_and_snapshot(self):
        items = c.prompts()
        packet = {
            "source": "id",
            "prompts": c.digest((items, c.LIMIT)),
            "codes": ["exact"] * len(items),
        }
        packet["codes"][2] = "missing"
        with (
            TemporaryDirectory() as folder,
            patch.object(c, "BASE", Path(folder)),
            patch.object(c, "identity", return_value="id"),
        ):
            c.write(c.file("base"), packet)
            results = c.report()
            self.assertIn(
                "| Starting student | Original | No | FACT | 23 | 1 | 0 | 0 | 0 | 0 | 23 | 11 |",
                results,
            )
            self.assertIn(
                "| Starting student | Add example | Original | Yes | 1 / 0 | 0 / 0 |",
                results,
            )
            for bad in (
                dict(packet, source="unknown"),
                dict(packet, codes=["exact"]),
                dict(packet, prompts="different"),
            ):
                with self.assertRaises(ValueError):
                    c.summarize(bad, "id")

    def test_queue_uses_checked_sources(self):
        from campaign import plan

        all_tasks = {t.key: t for t in plan()}
        for j in c.jobs():
            self.assertEqual(j, all_tasks[j.key])
            if j.key.endswith("-teacher"):
                self.assertEqual(j.command[0], "./vllm-run")
            else:
                self.assertEqual(j.command[0], "./torch-run")
                self.assertEqual(len(j.requires), 1)
