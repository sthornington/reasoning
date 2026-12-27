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
