"""Re-solve generated problems independently and check crossover controls."""

import re
import unittest
from unittest.mock import patch

import rule_switch as r


class RuleQuestions(unittest.TestCase):
    def test_derive_targets_from_actual_text(self):
        seen = set()
        words = set()
        for split, group in r.validate_cases().items():
            self.assertEqual(len(group), r.SIZES[split] * 8)
            for i, q in enumerate(group):
                if q.domain == "logic":
                    names = q.prompt[7:].split(" holds a key.")[0].split(", ")
                    if i % 4 == 0:
                        self.assertNotIn(frozenset(names), seen)
                        seen.add(frozenset(names))
                    claims = re.findall(r"holder is (not )?one of \[(.*?)\]", q.prompt)
                    self.assertEqual(len(claims), 4)
                    self.assertEqual(sum(bool(neg) for neg, _ in claims), 2)
                    counts = {
                        n: sum(
                            (n in pair.split(", ")) ^ bool(neg) for neg, pair in claims
                        )
                        for n in names
                    }
                    self.assertEqual(sorted(counts.values()), [1, 2, 2, 3])
                    self.assertEqual(
                        counts[q.answer], 1 if "Exactly one" in q.prompt else 3
                    )
                else:
                    clues = re.findall(
                        r"My (\w+) is the (\w+) letter of (\w+)\.", q.prompt
                    )
                    order = {"first": 0, "second": 1, "third": 2, "last": -1}
                    parts = {k: w[order[j]] for k, j, w in clues}
                    self.assertEqual(
                        q.answer, parts["head"] + parts["middle"] + parts["tail"]
                    )
                    self.assertEqual(len(set(q.answer)), 3)
                    if i % 4 == 0:
                        terms = {w for _, _, w in clues}
                        self.assertFalse(words & terms)
                        words.update(terms)
                self.assertEqual(group[i ^ 3].answer, q.answer)
                self.assertNotEqual(group[i ^ 1].answer, q.answer)
                self.assertNotEqual(group[i ^ 2].answer, q.answer)
                if q.domain == "riddle":
                    self.assertEqual(
                        sorted(q.prompt.split(". ")),
                        sorted(group[i ^ 3].prompt.split(". ")),
                    )

    def test_training_split_is_separate(self):
        self.assertNotEqual(r.marker("teacher", "train"), r.marker("teacher"))
        self.assertRaises(ValueError, r.marker, r.BASE, "train")
        self.assertIn(r.INPUTS, r.trial("teacher", "train").requires)
        self.assertIn(r.marker("teacher"), r.trial(r.BASE).requires)
        self.assertNotIn(r.marker("teacher"), r.trial("teacher", "train").requires)

    def test_sequence_integrity(self):
        data = {s: [[j] for j in range(len(r.prompts(s)))] for s in r.SIZES}
        with patch.object(
            r, "TOKENS", {s: r.digest((r.prompts(s), d)) for s, d in data.items()}
        ):
            r.validate(data)
            data["train"].reverse()
            self.assertRaises(ValueError, r.validate, data)
