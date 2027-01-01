"""Cross the digit the model needs with a matched irrelevant digit."""

from itertools import pairwise
from unittest import TestCase

import dense_three_digit_report as report

p = report.p


class DigitInterventions(TestCase):
    def test_only_one_difference_per_edge(self):
        seq = [p.DIGIT + 1] * 4
        for place in range(3):
            for y in range(int(place == 0), 10):
                seq[3] = p.DIGIT + y
                labels, rows = p.crossed(seq, 3, 0, seq[3], place)
                self.assertNotEqual(*labels)
                self.assertEqual(
                    [r[3] for r in rows], [labels[0]] * 2 + [labels[1]] * 2
                )
                self.assertEqual([r[0] for r in rows], list(labels) * 2)
                self.assertTrue(all(r[1:3] == seq[1:3] for r in rows))
                self.assertGreaterEqual(min(labels), p.DIGIT + int(place == 0))
        self.assertRaises(ValueError, p.crossed, seq, 0, 3, seq[0], 1)

    def test_locate_complete_numbers(self):
        num = [p.DIGIT + 1, p.DIGIT + 2, p.DIGIT + 3]
        history = [20] + (num + [20]) * 4 + [p.DIGIT]
        self.assertEqual(p.card_positions(history)[2], [9, 10, 11])
        self.assertRaises(ValueError, p.card_positions, history[4:])

    def test_interleaving_and_contrast_sign(self):
        def logits(k, winner=None):
            return (
                p.DIGIT + k if winner is None else winner,
                8,
                *[4 * int(i == k) for i in range(10)],
            )

        tags = (p.DIGIT, p.DIGIT + 1)
        examples = [(0, 0, 5, tags)]
        runs = [
            v
            for i in range(4)
            for v in [logits(i // 2), logits(i % 2), logits(i // 2, 2)]
        ]
        data = report.score(examples, runs, ("right", "other", "stop"))
        self.assertEqual(data["right"][0], [8, 0, 8, 1, 1, 4, 0])
        self.assertEqual(data["other"][0], [0, 8, -8, 0, 0, 2, 0])
        self.assertEqual(data["stop"][0], [8, 0, 8, 1, 0, 0, 4])
        self.assertEqual(report.compare(data, "right", "other"), [16, 1, 0])
        self.assertRaises(
            ValueError, report.score, examples, runs[1:], ("right", "other", "stop")
        )

    def test_drop_and_restore(self):
        jobs = list(p.jobs())
        self.assertEqual(len(set(p.MODES.values())), 13)
        for k in p.LINKS:
            self.assertEqual(p.MODES[f"b{k}"] ^ p.MODES[f"minus{k}"], 63)
        for a, b in pairwise(jobs):
            self.assertIn(a.marker, b.requires)
        self.assertEqual(jobs[-1].marker, p.marker(p.RESET))
