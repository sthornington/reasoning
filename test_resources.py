"""Recovery checks for interrupted generation and the GB10 RAM guard."""

import unittest
from unittest.mock import MagicMock, patch

from budget_tail import combine
from memory_watch import FLOOR, main


class ResourceTests(unittest.TestCase):
    def test_only_unfinished(self):
        wrong = {"uid": "a", "done": True, "correct": False}
        old = [wrong, {"uid": "b", "done": False, "correct": False}]
        retry = {"uid": "b", "done": True, "correct": True}
        self.assertEqual(combine(old, {"b": retry}), [wrong, retry])
        for changes in ({}, {"a": retry}, {"a": wrong, "b": retry}):
            with self.assertRaises(ValueError):
                combine(old, changes)

    def test_low_memory(self):
        with (
            patch("memory_watch.available", return_value=FLOOR - 1),
            patch("memory_watch.subprocess.Popen") as launch,
        ):
            with self.assertRaises(RuntimeError):
                main([])
            launch.assert_not_called()

    def test_pressure_kills_only_child(self):
        proc = MagicMock()
        proc.poll.return_value = None
        with (
            patch("memory_watch.available", side_effect=[2 * FLOOR, FLOOR - 1]),
            patch("memory_watch.subprocess.Popen") as launch,
        ):
            launch.return_value.__enter__.return_value = proc
            with self.assertRaises(RuntimeError):
                main(["trial.py"])
            proc.kill.assert_called_once()
            proc.wait.assert_called_once()
