"""Test signs, selection, balance and registration without reading model outputs."""

import unittest

import dense_card_numbers_report as report

n = report.n


def sample():
    xs = []
    for i in range(48):
        for j, label in enumerate((n.NO, n.YES, n.YES, n.NO)):
            xs.append([[1, 17, i, j // 2, j % 2, 34, 35, 6566, 1058], label])
    return xs


def simulate(xs, bias=0, signal=1):
    data = []
    for _, label in xs:
        x = bias + signal * (1 if label == n.YES else -1)
        data.append(
            [n.YES if x >= 0 else n.NO, [10.0, 10.0, 10.0 - x / 2, 10.0 + x / 2]]
        )
    return data


class Numbers(unittest.TestCase):
    def test_balance(self):
        data = sample()
        n.validate(data)
        data[0][0][2] = 48
        with self.assertRaises(ValueError):
            n.validate(data)
        self.assertEqual(len(set(n.NAMES)), 24)
        self.assertTrue(set(n.NAMES).isdisjoint(n.d.NAMES))

    def test_signed_interaction(self):
        xs = sample()[:8]
        for bias in (0, 3, -3):
            m = n.metrics(xs, simulate(xs, bias, 1))
            self.assertEqual([x[0] for x in m], [1.0, 1.0])
            self.assertEqual([x[2] for x in m], [bias, bias])
            self.assertEqual(m[0][-1], int(bias == 0))
        self.assertEqual(n.metrics(xs, simulate(xs, 3, 0))[0][0], 0)

    def test_disjoint_selection(self):
        base = [4, 5, 8, 17, 21, 22]
        pairs = n.candidates(base)
        self.assertEqual(len(pairs), 66)
        self.assertTrue(all(mask.bit_count() == 18 for mask in pairs))
        first, second, third = list(pairs)[:3]
        xs = sample()[: n.N]
        raw = dict.fromkeys([0, n.m.mask(base), *pairs], simulate(xs))
        raw[first] = simulate(xs, 6, 4)
        raw[second] = simulate(xs, 0, 3)
        raw[third] = simulate(xs, 0, -1)
        plan = n.choose(base, xs, raw)
        for key, pair in zip(n.METHODS, (first, second, third), strict=True):
            self.assertEqual(plan[key], sorted(base + pairs[pair]))
        with self.assertRaises(ValueError):
            n.choose(base, sample(), raw)
        del raw[third]
        with self.assertRaises(ValueError):
            n.choose(base, xs, raw)

    def test_table(self):
        xs = sample()[: n.N]
        lines = report.describe(
            xs, {0: simulate(xs), 1: simulate(xs, 1, 2)}, {n.u.UNION: 0, n.SIGN: 1}
        )
        self.assertTrue(any("+1.0000 to +1.0000" in line for line in lines))
        for line in lines:
            if line.startswith("|"):
                self.assertEqual(line.count("|"), 10)
        prompt, fit, test = n.jobs()
        self.assertIn(prompt.marker, fit.requires)
        self.assertEqual(test.requires, (fit.marker,))
