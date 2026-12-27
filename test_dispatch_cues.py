"""No answer, example or assignment changes when the teacher's prompt changes."""

import unittest
from collections import Counter

from dispatch_cues import FORMS, prompts, signature
from dispatch_study import ARMS, examples, models


class CueTests(unittest.TestCase):
    def test_cues_preserve_the_training_pairs(self):
        original = examples("fit")
        self.assertEqual(prompts("repeat"), original)
        self.assertEqual(len(set(map(signature, FORMS))), 4)
        for form in FORMS:
            qs = prompts(form)
            for i, (a, b) in enumerate(zip(original, qs, strict=True)):
                self.assertEqual((a.gold, a.uid, a.system), (b.gold, b.uid, b.system))
                x, *before, end = a.user.splitlines()
                y, *after, tail = b.user.splitlines()
                self.assertEqual(end, tail)
                self.assertEqual(x != y, form in ("query", "both"))
                self.assertEqual(
                    x.split("speed ")[1],
                    y.split("speed ")[1] if x == y else y.split("speed is ")[1],
                )
                self.assertIn(x.split()[1][:-1], y)
                self.assertEqual(
                    before != after, form in ("records", "both") and bool(i % 4)
                )
                self.assertEqual(before, [r.split(" result — ")[-1] for r in after])
        self.assertEqual(
            Counter(q.gold.split()[0] for q in original),
            dict.fromkeys(["FACT", "WEB", "YES", "NO"], 96),
        )

    def test_distinct_edits(self):
        self.assertEqual(len(dict(models(1917))), len(ARMS))
