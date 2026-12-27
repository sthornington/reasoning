"""Counterfactual prompt isolation, per-call scoring and replay checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import history_study as h
from inquiry import write
from thinking_tools import repeats


def source():
    return [
        {
            "uid": q["uid"],
            "facts": True,
            "history": h.CARDS[h.TOPICS.index(q["name"])] + "\n",
        }
        for q in h.cases()
    ]


class HistoryTests(unittest.TestCase):
    def test_only_history_changes(self):
        saved = source()
        inputs = [h.prompts(frame, saved) for frame in h.FRAMES]
        for i, q in enumerate(h.cases()):
            old, ack, full = [v[i] for v in inputs]
            self.assertTrue(all(s[0] == h.SYSTEM for s in (old, ack, full)))
            self.assertEqual(
                old[1], q["q"] + "\n" + saved[i]["history"] + "Next action?"
            )
            self.assertEqual(ack[1].replace("Previous action completed.\n", ""), old[1])
            self.assertEqual(full[1].replace(" (FACT " + q["name"] + ")", ""), ack[1])
            self.assertTrue(repeats({**saved[i], "history": saved[i]["history"] * 2}))
            self.assertFalse(repeats(saved[i]))
            self.assertFalse(repeats({**saved[i], "history": "other\nother\n"}))
        saved[2]["history"] += saved[1]["history"]
        self.assertFalse(repeats(saved[2]))
        with self.assertRaises(ValueError):
            h.prompts(h.FRAMES[0], saved[::-1])

    def test_next_action_errors(self):
        q = next(h.cases())
        for text, expected in [
            ("FACT " + q["name"], "repeat"),
            ("FACT " + h.TOPICS[-1], "other card"),
            ("WEB " + q["month"], "correct"),
            ("WEB 2024-12", "other month"),
            ("YES 123 5.4", "early"),
            ("WEB", "invalid"),
        ]:
            self.assertEqual(h.classify(q, (text, 10, True), 24), expected)
            self.assertEqual(h.classify(q, (text, 24, False), 24), "cut")
        with self.assertRaises(ValueError):
            h.classify(q, ("WEB", 25, True), 24)

    def test_matching_complete_panels(self):
        metadata = {"seed": 1}
        with (
            TemporaryDirectory() as tmp,
            patch.object(h, "ROOT", Path(tmp)),
            patch.object(h, "setup", return_value=(metadata, None)),
        ):
            for mode in h.MODES:
                for index, frame in enumerate(h.FRAMES):
                    panel = [
                        {
                            "uid": q["uid"],
                            "outcome": "correct" if i < index * 10 else "repeat",
                        }
                        for i, q in enumerate(h.cases())
                    ]
                    data = {
                        "meta": metadata,
                        "mode": mode,
                        "frame": frame,
                        "rows": panel,
                    }
                    write(h.path("teacher", mode, frame), data)
                    with self.assertRaises(ValueError):
                        h.checked({**data, "rows": panel[::-1]}, metadata, mode, frame)
            self.assertFalse(h.results())
            write(h.ROOT / "teacher" / "complete.json", metadata)
            lines = h.results()
            self.assertEqual(sum(x.startswith("| 120B") for x in lines), 6)
            for line in lines:
                if line.startswith("| 120B") and h.FRAMES[-1] in line:
                    self.assertIn("| 20 | 10 | 4 |", line)
                    self.assertIn("| 20 | 0 | 10 | 0 |", line)

    def test_scheduling(self):
        from campaign import plan

        jobs = list(plan())
        self.assertEqual(jobs.count(h.job("teacher")), 1)
        for s in h.SEEDS:
            for n in h.students(s):
                self.assertEqual(jobs.count(h.job(n)), 1)
                self.assertIn(h.job("teacher").marker, h.job(n).requires)

    def test_reading_deltas(self):
        import thinking_tools as t

        def rows(hit):
            return {
                "digest": "matching",
                "rows": [
                    {
                        "uid": q["uid"],
                        "facts": True,
                        "web": True,
                        "correct": i in hit,
                        "done": True,
                        "lengths": [2, 3],
                    }
                    for i, q in enumerate(h.cases())
                ],
            }

        short = {
            (w, k): rows({0, 1, 2})
            for w in t.WORDS
            for k in ("independent", "supplied")
        }
        long = {(w, k): rows({0, 1, 3} if k == "supplied" else {2}) for w, k in short}
        with (
            TemporaryDirectory() as d,
            patch.object(t, "ROOT", Path(d)),
            patch.object(t, "config", return_value={}),
            patch.object(t, "direct", return_value=short),
            patch.object(t, "checked", return_value=long),
        ):
            self.assertEqual(t.complete_results(), [])
            write(Path(d) / "teacher/measured.json", {})
            table = t.complete_results()
            self.assertIn("| 120B | Name | 3 | 1 | 3 | 1 | 1 | 1 | 3 | 1 |", table)
