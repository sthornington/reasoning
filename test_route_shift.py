import re
import unittest

from relay_study import DIRECT, panel
from route_shift import ARMS, FIT, description, paired, transform


def resolve(text):
    *cards, last = text.splitlines()
    edges = dict(re.findall(r"([A-Z]) -> ([A-Z])", text))
    pos = re.search(r"Start at ([A-Z])", last)[1]
    steps = int(re.search(r"first ([1-6]) ", last)[1])
    if len(edges) != 18 or len(cards) != 6:
        raise ValueError("Malformed chain")
    for i in range(steps):
        pos = re.search(pos + r" -> ([A-Z])", cards[i])[1]
    return pos, steps, cards


class ShiftTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"system": DIRECT, "user": q.prompt, "gold": q.gold} for q in panel(FIT)
        ]

    def test_same_correct_targets_even_and_odd(self):
        odd = paired(self.rows, "shift")
        even = paired(self.rows, "permuted")
        self.assertEqual(
            description(self.rows, "shift")["counts"], [96, 0, 96, 0, 96, 0]
        )
        self.assertEqual(
            description(self.rows, "permuted")["counts"], [0, 96, 0, 96, 0, 96]
        )
        for original, a, b in zip(self.rows, odd, even, strict=True):
            x, k, xlines = resolve(a["user"])
            y, n, ylines = resolve(b["user"])
            self.assertEqual([x, y, a["gold"], b["gold"]], [original["gold"]] * 4)
            self.assertEqual(n, k + 1)
            self.assertEqual([s[8:] for s in xlines[:-1]], [s[8:] for s in ylines[1:]])
            self.assertEqual(
                set(re.findall(r"\b[A-Z]\b", a["user"])),
                set(re.findall(r"\b[A-Z]\b", b["user"])),
            )

    def test_no_answer_recovery_or_evaluation_prompts(self):
        for arm in ARMS:
            with self.assertRaises(ValueError):
                paired(self.rows[:-1], arm)
            changed = [dict(r, gold="?") for r in self.rows]
            self.assertTrue(all(r["gold"] == "?" for r in paired(changed, arm)))
            changed[0]["user"] = panel("depth_final")[0].prompt
            with self.assertRaises(ValueError):
                paired(changed, arm)
        with self.assertRaises(ValueError):
            transform("bad", 0)
