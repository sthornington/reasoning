"""Check conditional action choice, independent cases and one-token interventions."""

import unittest
from collections import Counter

import dense_evidence_capture as study

cases = study.cases


class Relevance(unittest.TestCase):
    def test_split_and_ideal_policy(self):
        rows = list(cases.panel())
        self.assertEqual(len(rows), 768)
        self.assertEqual(len({q["user"] for q in rows}), 768)
        for part, start in enumerate((0, 384)):
            split = rows[start : start + 384]
            self.assertEqual({q["index"] // 12 for q in split}, {part})
            self.assertEqual(
                Counter(q["gold"] for q in split), {key: 96 for key in cases.WORDS}
            )
            labels = [cases.WORDS[q["gold"]][0] for q in split]
            for mode in (False, True):
                self.assertEqual(
                    study.metrics(labels, labels, mode),
                    [48, 48, 96, 96, 48, 48, 24, 24, 24, 24, 24],
                )
                blind = [study.FACT] * len(labels)
                self.assertEqual(
                    study.metrics(blind, labels, mode),
                    [48, 0, 0, 0, 0, 0, 24, 0, 0, 0, 0],
                )
                polarity = [
                    study.NO if y == study.YES else study.YES if y == study.NO else y
                    for y in labels
                ]
                self.assertEqual(
                    study.metrics(polarity, labels, mode),
                    [48, 48, 96, 0, 48, 48, 24, 24, 24, 24, 24],
                )

    def test_evidence_prefixes(self):
        rows = list(cases.panel())
        for i in range(0, len(rows), 8):
            states = rows[i : i + 8]
            for j, q in enumerate(states):
                lines = q["user"].splitlines()
                first = states[(0, 1, 2, 3, 0, 1, 2, 0)[j]]["user"].splitlines()[:-1]
                self.assertEqual(first, lines[: len(first)])
                actions = [v for v in lines if v.startswith("Action ")]
                self.assertEqual(
                    lines[-1], f"Lookups remaining: {2 - len(actions)}. Next action?"
                )
                self.assertEqual(len(actions), int(j > 3) + int(j == 7))
                self.assertEqual(
                    actions[-1].split()[1] if actions else "",
                    ("", "", "", "", "FACT", "FACT", "WEB", "WEB")[j],
                )
            if states[0]["contrast"]:
                prompts = [q["user"].split() for q in states]
                a, b, c, d = prompts[:4]
                self.assertEqual(cases.changed(a, b), cases.changed(c, d))
                self.assertEqual(cases.changed(a, c), cases.changed(b, d))
                self.assertEqual(
                    cases.changed(a, b), cases.changed(prompts[4], prompts[5])
                )
                self.assertNotEqual(cases.changed(a, b), cases.changed(a, c))

    def test_reject_mismatched_lengths_and_repeated_changes(self):
        for before, after in (([1], [2, 3]), ([1], [1]), ([1, 2], [2, 1])):
            with self.assertRaises(ValueError):
                cases.changed(before, after)
        self.assertEqual(len({w.marker for w in study.jobs()}), 4)
        for k in study.FILES:
            s = study.capture(k)
            self.assertEqual(s.N, 792)
            self.assertEqual(s.stage(k).RUN.count("ids[4]=19267; ids[5]=1488;"), 1)
