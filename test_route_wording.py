"""Check that the seventh line is always irrelevant and all deployment pairs match."""

import re
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from relay_study import panel
from route_wording import FINAL, KINDS, STEPS, destination, trials, validate
from route_wording_report import compare, groups
from skills_probe import digest


class WordingTests(unittest.TestCase):
    def test_watchdog_only_resumes_started_cpu_evaluation(self):
        import check_queue as watch

        with TemporaryDirectory() as tmp, patch.object(watch, "ROOT", Path(tmp)):
            pending = (
                watch.ROOT
                / "cognition/relay/compact_1917_joint/wording/BF16/answers.partial"
            )
            self.assertNotIn("route-bf16", [j for j, _, _ in watch.jobs()])
            pending.parent.mkdir(parents=True)
            pending.write_text("partial")
            (task,) = (j for j in watch.jobs() if j[0] == "route-bf16")
            name, command, marker = task
            self.assertIn("CUDA_VISIBLE_DEVICES=", command)
            self.assertEqual(marker, pending.with_name("complete.json"))
            with (
                patch.object(watch, "jobs", return_value=[task]),
                patch.object(watch, "gpu_busy", return_value=True),
                patch.object(watch, "active", return_value=True),
                patch.object(watch.subprocess, "run") as start,
            ):
                now = pending.stat().st_mtime
                self.assertEqual(watch.inspect(now, {})["running"], [name])
                self.assertIn(
                    "no recent CPU route responses",
                    watch.inspect(now + 1201, {})["review"],
                )
                start.assert_not_called()

    def test_files_separate_and_early_answers_stay_on_route(self):
        self.assertNotEqual(destination("BF16"), destination("Q4_K_M"))
        with self.assertRaises(ValueError):
            destination("unknown")
        items = trials()
        early = []
        for t in items:
            start = re.search(r"(?:Start at|Begin on) ([A-Z])\.", t[5])[1]
            edges = dict(re.findall(r"([A-Z]) -> ([A-Z])", t[5]))
            early.append({"done": True, "answer": edges[start]})
        data = groups(items, early)
        for group in data.values():
            self.assertEqual(set(group.values()), {(False, False, False, True)})

    def test_original_and_new_wording_same_routes(self):
        items = trials()
        self.assertEqual(len(items), 576)
        self.assertEqual(items, trials())
        unchanged = Counter(t[5] for t in items if t[4] == "new" and not t[3])
        self.assertEqual(
            unchanged,
            Counter(
                q.prompt for q in panel(FINAL) if int(q.uid.split("-")[-2]) in STEPS
            ),
        )
        keys = {}
        for i, step, j, extend, kind, text, gold, options, tail in items:
            k = (i, step, j)
            first_six = "\n".join(text.splitlines()[:6])
            edges = dict(re.findall(r"([A-Z]) -> ([A-Z])", text))
            start = re.search(r"(?:Start at|Begin on) ([A-Z])\.", text)[1]
            self.assertEqual(
                keys.setdefault(k, (first_six, start, gold)), (first_six, start, gold)
            )
            letter = start
            for _ in range(step):
                letter = edges[letter]
            self.assertEqual(letter, gold)
            self.assertIn(gold, options)
            self.assertFalse(set(options) & set(tail))
            self.assertEqual(len(edges), 21 if extend else 18)
            if extend:
                self.assertEqual(set(edges.values()) - set(edges), set(tail))
        self.assertEqual(len(keys), 144)

    def test_matching_counts_and_validation(self):
        items = trials()
        rows = [
            {
                "id": digest(t),
                "answer": t[8][0] if t[3] else t[6],
                "done": True,
                "tokens": 2,
                "seconds": 0.1,
            }
            for t in items
        ]
        with patch("route_wording.identity", return_value={}):
            validate({"spec": {}, "rows": rows}, items)
            with self.assertRaises(ValueError):
                validate({"spec": {}, "rows": rows[::-1]}, items)
            with self.assertRaises(ValueError):
                validate({"spec": {}, "rows": rows[:-1]}, items)
        data = groups(items, rows)
        for step in STEPS:
            for kind in KINDS:
                x = data[step, kind, True]
                y = data[step, kind, False]
                self.assertEqual(compare(x, y)[:3], (0, 72, "-100.00"))
                self.assertEqual(sum(v[2] for v in x.values()), 72)
                self.assertEqual(sum(v[2] for v in y.values()), 0)
                with self.assertRaises(ValueError):
                    compare(x, {})
