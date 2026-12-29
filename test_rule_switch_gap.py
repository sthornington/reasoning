from unittest import TestCase

import rule_switch_gap as s


class SwitchGap(TestCase):
    @staticmethod
    def repeats(v):
        return [[x, 0, False] for x in v] * 12

    def test_counterfactual_shift_blocks_fixed_cutoff(self):
        rows = self.repeats([1, -1, 6, 4])
        self.assertEqual(s.means(rows), [2, 2, 5, -3])
        self.assertEqual(s.fit(rows), (0, 5))
        self.assertEqual(s.summary(rows, s.fit(rows)), [12, 0, 0, 0, 12, 0])
        self.assertEqual(s.summary(rows, (-2, 3))[-2], 0)

    def test_threshold_tie_breaks_to_web(self):
        self.assertFalse(s.correct((0, -1, 1, -1), (0, 0)))
        self.assertTrue(s.correct((1, 0, 2, 0), (0, 0)))
        self.assertEqual(s.summary(self.repeats([0, -1, 1, 0]), (0, 0))[:2], [12, 0])
        self.assertRaises(ValueError, s.quads, [[1.0]] * 47)

    def test_two_directions_telescope(self):
        cut = [18] * 8 + [9] * 10 + [0] * 7 + [18]
        cut[7] = 0
        depths = s.h.boundaries(cut)
        tab = {
            str(i): {
                "Prefix": self.repeats((i + 1, -1, i + 4, 1)),
                "Tail": self.repeats((27 - i, -1, 30 - i, 1)),
            }
            for i in depths
        }
        d = s.effects(tab, cut)
        self.assertEqual(len(d), 18)
        self.assertEqual(
            [sum(col) for col in zip(*d.values(), strict=True)],
            [
                a - b
                for a, b in zip(
                    s.means(tab["26"]["Prefix"]),
                    s.means(tab["0"]["Prefix"]),
                    strict=True,
                )
            ],
        )
