import re
import unittest
from collections import defaultdict

import route_suffix as study
from relay_depth import STUDY


class SuffixTests(unittest.TestCase):
    def test_new_table_sets_and_conditional_targets(self):
        items = study.panel(study.NEW)
        self.assertEqual(len(items), 576)
        old = {
            q.prefix for tag in STUDY if tag != "depth_suffix" for q in study.panel(tag)
        }
        table = {}
        groups = defaultdict(dict)
        for q in items:
            i, word, changed, depth, j = q.uid.split("-")
            self.assertNotIn(q.prefix, old)
            self.assertEqual(table.setdefault((i, changed), q.prefix), q.prefix)
            node = re.search(r"(?:Start at|Begin on) ([A-Z])\.", q.prompt)[1]
            for step, card in enumerate(q.prefix.splitlines(), 1):
                if step <= int(depth):
                    node = re.search(node + r" -> ([A-Z])", card)[1]
            self.assertEqual(node, q.gold)
            groups[i, depth, j][word, changed] = q
        self.assertEqual(len(set(table.values())), 48)
        self.assertEqual(len(groups), 144)
        for (_, depth, _), d in groups.items():
            self.assertEqual(len(d), 4)
            for word in study.WORDS:
                a, b = (d[word, z] for z in "01")
                self.assertEqual(a.gold == b.gold, depth == "5")
                self.assertEqual(
                    sum(i != j for i, j in zip(a.prompt, b.prompt, strict=True)), 3
                )
                self.assertEqual(a.prefix.splitlines()[:5], b.prefix.splitlines()[:5])
                self.assertEqual(a.options, b.options)
            for z in "01":
                self.assertEqual(d["alternate", z].gold, d["training", z].gold)

    def test_native_and_deployed_distinct_and_serialized(self):
        for arm in study.ARMS:
            a = study.job(arm)
            b = study.job(arm, study.FMT)
            self.assertIn(a.marker, b.requires)
            self.assertNotEqual(a.marker, b.marker)
            self.assertEqual(b.command[:2], ("flock", ".local/gpu.lock"))
            self.assertIn((study.FINAL, "direct"), study.panels(arm, study.FMT))
        self.assertEqual(study.job("teacher").command[0], "./vllm-run")
        with self.assertRaises(ValueError):
            study.name("teacher", study.FMT)

    def test_repetition_is_not_stability_or_reversal(self):
        from suffix_report import difference, scores

        qs = study.panel(study.NEW)
        gold = [{"uid": q.uid, "done": True, "answer": q.gold} for q in qs]
        perfect = scores(gold)
        same = scores([dict(r, answer="X") for r in gold])
        for word in study.WORDS:
            self.assertEqual(len(perfect[word]["both"]), 72)
            self.assertEqual(len(perfect[word]["sets"]), 24)
            self.assertEqual(perfect[word]["same"], {5: 72, 6: 0})
            self.assertEqual(same[word]["same"], {5: 72, 6: 72})
            self.assertFalse(same[word]["both"])
            self.assertEqual(
                difference(perfect[word], same[word])[2:],
                (72, 0, "+100.00", "+100.00 to +100.00", 24, 0),
            )
        gold[0]["answer"] = ""
        gold[0]["done"] = False
        edited = scores(gold)
        self.assertEqual(
            difference(edited["training"], perfect["training"])[:4], (0, 1, 0, 1)
        )
        self.assertEqual(len(edited["training"]["sets"]), 23)
        self.assertEqual(edited["alternate"], perfect["alternate"])
        with self.assertRaises(ValueError):
            scores(gold[::-1])

    def test_timing_or_result_changes_rejected(self):
        from unittest.mock import patch

        record = {
            "spec": {"model": "test"},
            "responses": {},
            "seconds": 1.0,
            "buffers": {"model": 1.0, "KV": 1.0, "compute": 2.0},
        }
        with (
            patch.object(study, "read", return_value=record),
            patch.object(study, "spec", return_value=record["spec"]),
            patch.object(study, "check", return_value=[]),
        ):
            for s, m in study.panels("shift", study.FMT):
                record["responses"][s + "-" + m] = study.digest([])
            self.assertEqual(len(study.checked("shift", study.FMT)), 2)
            record["seconds"] = float("nan")
            with self.assertRaises(ValueError):
                study.checked("shift", study.FMT)
            record["seconds"] = None
            record["responses"][study.FINAL + "-direct"] = "changed"
            with self.assertRaises(ValueError):
                study.checked("shift", study.FMT)
