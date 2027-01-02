import unittest
from unittest.mock import patch

import dense_three_exchange_report as r

t = r.t
s = r.s


def plans():
    # Nine physically eligible layers, with two distinct removable positions each.
    before = []
    for i, n in enumerate(s.pack.rank.SIZES):
        count = n // 2 - (1 if i in range(1, 10) else 0)
        before.extend([[i, j] for j in range(count)])
    # Round-robin removal keeps every layer eligible.
    before = sorted(before, key=lambda z: (z[1], z[0]))
    large = before[:80]
    extra = []
    for i in range(1, 10):
        size = s.pack.rank.SIZES[i]
        free = size // 2 - sum(a == i for a, _ in large)
        extra.extend([[i, size - 1 - j] for j in range(free)])
    extra = sorted(extra, key=lambda z: (s.pack.rank.SIZES[z[0]] - z[1], z[0]))
    return large, large + extra[:26]


class ExchangeTests(unittest.TestCase):
    def test_swaps_keep_all_widths(self):
        large, small = plans()
        grams = [
            [[[int(a == b) * (1 + a) for a in range(n)] for b in range(n)]] * 7
            for n in s.pack.rank.SIZES
        ]
        proposed = s.proposals(large, small, grams)
        self.assertEqual([i for i, _, _ in proposed], list(range(1, 10)))
        for i, a, b in proposed:
            actual = s.shift(small, [[i, a, b]])
            self.assertEqual(actual[:80], large)
            self.assertEqual(
                list(map(len, s.pack.layout(actual))),
                list(map(len, s.pack.layout(small))),
            )
            self.assertIn([i, b], actual)
            self.assertNotIn([i, a], actual)
        with self.assertRaises(ValueError):
            s.shift(small, [proposed[0], proposed[0]])
        with self.assertRaises(ValueError):
            s.shift(small, [[*small[0], 12]])

    def test_score_change_is_paired(self):
        baseline = [[1 if i % 2 == 0 else -1] * 3 for i in range(128)]
        offset = [[v + 1.5 for v in x] for x in baseline]
        self.assertEqual(s.metrics(baseline, offset, 0, 0), [0, 1.5, 32, 0, 32, 0])
        inverted = [[-v for v in x] for x in baseline]
        self.assertEqual(s.metrics(baseline, inverted, 64, 0), [4, 2, 32, 0, 32, 0])
        with self.assertRaises(ValueError):
            s.metrics(baseline, inverted[:63], 0, 0)

    def test_rank_excludes_check_and_other_heads(self):
        _large, small = plans()
        kept = s.pack.layout(small)
        options = [
            [i, next(j for l, j in small[80:] if l == i), kept[i][1]]
            for i in range(1, 10)
        ]
        data = {"parent": [[0] * 3] * 128}
        for i, a, b in options:
            data[str(i)] = [None, None, [[i * (j % 2), 9 - i, 0] for j in range(128)]]
        with patch.object(s, "design", return_value=(small, options)):
            outputs = s.plans(data)
            self.assertEqual(outputs[s.BEST], s.shift(small, options[:2]))
            self.assertEqual(outputs[s.WORST], s.shift(small, options[-2:]))
            self.assertEqual(outputs[s.RESET], small)
            self.assertNotEqual(outputs[s.RANDOM], outputs[s.BEST])
            for i, a, b in options:
                data[str(i)][2][64:] = [[1000.0 * (9 - i), 0, -1.0]] * 64
                for x in data[str(i)][2]:
                    x[1] = 13
            self.assertEqual(outputs, s.plans(data))

    def test_deployment_isolation(self):
        for arm in t.ORDER:
            other = t.physical(arm)
            trial, support = t.suite(arm)
            self.assertIsNot(other, t.m.old.trial.trial.physical)
            self.assertIs(trial.trial.physical, other)
            self.assertIs(support.engine.physical, other)
            self.assertIs(support.test.physical, other)
            self.assertIsNot(other.engine(), t.m.old.trial.trial.physical.engine())
            self.assertEqual(
                t.stage(arm, t.TASK).gain.head(t.FROZEN), t.m.head(t.C, t.FROZEN)
            )
        with self.assertRaises(ValueError):
            t.physical("other")
        with self.assertRaises(ValueError):
            t.identity(t.BASE, t.TOOL, t.m.FACTOR)

    def test_prerequisites(self):
        seen = []
        for p, a in [(t.TASK, k) for k in t.WRITES] + [
            (k, t.FROZEN) for k in (t.TOOL, *t.LOGIC)
        ]:
            for arm, j in zip(t.ORDER, t.jobs(p, a), strict=True):
                self.assertIn(s.READY, j.requires)
                self.assertIn(t.m.old.fit.marker(t.m.SOURCE), j.requires)
                self.assertEqual(j.command[-4:], (t.SCRIPT.name, arm, p, a))
                self.assertEqual(j.marker, t.marker(arm, p, a))
                self.assertNotIn(j.marker, seen)
                if arm == t.RESET:
                    self.assertIn(t.marker(t.BASE, p, a), j.requires)
                seen.append(j.marker)
        self.assertEqual(len(seen), 35)
        self.assertLessEqual(set(seen), set(r.milestones()))
