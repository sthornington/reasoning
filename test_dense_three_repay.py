import unittest

import dense_three_repay_report as r

t = r.trial


class PaidRepair(unittest.TestCase):
    def test_ranking_requires_two_directions(self):
        rows = [[i, 0, 0] for i in t.s.BLOCKS]
        rows[0][1:] = [24, 1]
        rows[1][1:] = [4, 5]
        rows[2][1:] = [5, 5]
        rows[3][1:] = [6, 5]
        self.assertEqual(t.choose(rows), 4)
        with self.assertRaises(ValueError):
            t.choose(rows[1:])

    def test_held_scenarios_and_complete_pairs(self):
        subset = t.screen.selection()
        for p in t.PANELS:
            ids = t.indices(p)
            self.assertFalse(set(subset) & set(ids))
            qs = t.screen.data.questions()[t.screen.data.section(p)]
            raw = [([2], qs[i].answer) for i in ids]
            got, bad = r.measure(p, raw)
            self.assertEqual(bad, 0)
            self.assertEqual(
                [len(got[k]) for k in r.paired.words.UNITS], [768, 384, 384, 192, 64]
            )
            self.assertEqual({v[1] for v in got["answer"]}, {4, 5, 6, 7})
            raw[0] = ([2], "unknown")
            got, bad = r.measure(p, raw)
            self.assertEqual(
                (len(got["answer"]), len(got["both"]), len(got["all"]), bad),
                # A reply occurs in both a change pair and a stability pair,
                # so two of the eight-answer sets are incomplete.
                (767, 190, 62, 1),
            )
        self.assertEqual(len(t.screen.questions()), 192)

    def test_grounds_for_payment(self):
        sizes = t.s.pack.rank.SIZES
        before = [[i, k] for i in range(1, 12) for k in range(5)][:53]
        after = before + [
            [i, k + 5]
            for i, n in zip(t.s.BLOCKS, (3, 2, 3, 4, 3, 3, 3, 6), strict=True)
            for k in range(n)
        ]
        train = [
            [[[int(j == k) * (1 + j) for k in range(n)] for j in range(n)]] * 7
            for n in sizes
        ]
        for i in t.s.BLOCKS:
            plans, pay = t.settle(i, before, after, train)
            self.assertEqual(len(pay), sum(j == i for j, k in after[53:]))
            self.assertFalse(any(j in (0, i) or [j, k] in after for j, k in pay))
            self.assertNotEqual(plans[t.FOCUS], plans[t.CONTROL])
            for arm in (t.FOCUS, t.CONTROL):
                self.assertEqual(plans[arm][-len(pay) :], pay)
                self.assertEqual(len(plans[arm]), len(after))
                self.assertEqual(plans[arm][: len(before)], before)

    def test_run_dependencies(self):
        selection = t.screen.job()
        build, first, last = t.jobs()
        self.assertIn(selection.marker, build.requires)
        self.assertIn(build.marker, first.requires)
        self.assertIn(first.marker, last.requires)
        self.assertEqual(first.command[-2:], (t.SCRIPT.name, t.PANELS[0]))
