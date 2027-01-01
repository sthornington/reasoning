import unittest

import dense_scale_source_report as r
from dense_scale_source_report import s


class FactorialExchange(unittest.TestCase):
    def test_interactions_share_credit(self):
        y = [
            10 + 5 * bool(k & 1) - 3 * bool(k & 2) + 12 * (k & 14 == 14)
            for k in range(16)
        ]
        for x, goal in zip(r.contributions(y), [5, 1, 4, 4], strict=True):
            self.assertAlmostEqual(x, goal)
        with self.assertRaises(ValueError):
            r.contributions(y[:-1])

    def test_offer_and_other_tokens(self):
        a, b = s.SOURCES
        seq = [[(1, a)] * 16 for _ in range(4)]
        for q in seq:
            q[15] = (-1, b)
        seq[0][7] = (-2, b)
        seq[1][8] = (-1, b)
        seq[2][8] = (-1, 7)
        seq[3][0] = (0, 4)
        self.assertEqual(r.flips(seq), (3, 1, 1, "inconclusive"))
        self.assertEqual(r.flips(seq, True), (3, 1, 2, "supports"))
        seq[1][7] = (-3, b)
        self.assertEqual(r.flips(seq), (3, 2, 1, "supports"))
        seq[0][8] = (-1, b)
        self.assertEqual(r.flips(seq, True), (3, 2, 3, "supports"))

    def test_matched_controls(self):
        a, b = s.SOURCES
        rows = [[(1, a)] * 16, [(2, a)] * 16, [(-1, b)] * 16] * 24
        lines = list(r.matched(s.f.GUIDE, rows))
        self.assertTrue(all("2.0000 | -1.0000 | 3.0000 | 24 | 12" in x for x in lines))
        with self.assertRaises(ValueError):
            list(r.matched(s.f.SAFE, rows[:-1]))

    def test_lookup_can_be_displaced_by_an_answer(self):
        a, b = s.SOURCES
        yes, no = (s.states.WORDS[k][0] for k in (s.states.YES, s.states.NO))
        rows = [[(1, winner)] * 16 for winner in (a, b, yes, yes, no, 3)]
        self.assertEqual(len(list(r.opening(s.f.GUIDE, rows))), len(r.MASKS))
        self.assertTrue(
            all(
                text.endswith("| 1 | 1 | 2 | 1 | 1 |")
                for text in r.opening(s.f.GUIDE, rows)
            )
        )
        self.assertEqual(r.flips(rows), (0, 0, 0, "inconclusive"))

    def test_duplicate_and_score_checks(self):
        row = s.REC.pack(4, 3, 99, 4) * 16
        seq = [[99, 100]]
        self.assertEqual(list(s.unpack(row * 2, seq)), [[(1, 99)] * 16])
        for data in (row, row * 3, row + row[:-1] + bytes([0])):
            with self.assertRaises(ValueError):
                list(s.unpack(data, seq))
        for invalid in (
            (4, 3, 100, 4),
            (4, 3, 0.5, 5),
            (4, 3, 100, 3),
            (4, 3, float("inf"), 4),
        ):
            with self.assertRaises(ValueError):
                list(s.unpack(s.REC.pack(*invalid) * 32, seq))

    def test_commands_and_markers(self):
        jobs = list(s.jobs())
        self.assertEqual([x.marker for x in jobs], list(r.milestones()))
        self.assertEqual(len({x.key for x in jobs}), 6)
        for i, item in enumerate(jobs):
            self.assertIn(s.native.BUILD, item.requires)
            self.assertIn(s.SCRIPT.name, item.command)
            if i % 2:
                self.assertIn(jobs[i - 1].marker, item.requires)
        with self.assertRaises(ValueError):
            s.marker(s.SEARCH, s.f.ZERO)
