"""Distinguish which crossed number affects the predicted answer."""

import unittest
from itertools import pairwise
from unittest.mock import patch

import dense_card_numbers_report as numeric
import dense_operand_axis as a
import dense_operand_axis_report as report
import dense_pair_budget as budget

n = a.n


def cases():
    with patch.object(a.u.t.v.t.search.season.b, "load") as load:
        load.return_value.TOPICS = []
        return list(a.examples())


def data(samples):
    result = []
    for i, q in enumerate(samples):
        value, t, x = q["values"]
        prompt = [1, 17, i // 24, i % 2, t, x, value, 34, 35, 6566, 1058]
        result.append([prompt, n.YES if q["gold"] == "YES" else n.NO])
    return result


def responses(samples, role="right", strength=1.0, bias=0.0):
    rows = []
    for i, q in enumerate(samples):
        v, t, d = q["values"]
        diff = {"right": v - t, "substitute": v - d, "opposite": t - d}[role]
        z = bias + strength * (1 if (diff > 0) == (i % 2 == 0) else -1)
        rows.append([n.YES if z >= 0 else n.NO, [20.0, 20.0, 10 - z / 2, 10 + z / 2]])
    return rows


class Axes(unittest.TestCase):
    def test_tokens(self):
        samples = cases()
        xs = data(samples)
        a.validate(xs)
        self.assertEqual(len({q["user"] for q in samples}), 2 * a.N)
        xs[0][0][6] += 1
        with self.assertRaises(ValueError):
            a.validate(xs)
        xs = data(samples)
        xs[-1][1] = n.NO
        with self.assertRaises(ValueError):
            a.validate(xs)

    def test_separation(self):
        samples = cases()[: a.N]
        xs = data(samples)
        for role, expect in (
            ("right", [0, 0, 0]),
            ("substitute", [1, 1, 0]),
            ("opposite", [1, 0, 1]),
        ):
            obs = a.metrics(xs, responses(samples, role))
            self.assertEqual([obs[k][0][0] for k in a.SETTINGS], expect)
            self.assertEqual(
                [obs[k][0][6] for k in a.SETTINGS], [4 * v for v in expect]
            )
            if role == "right":
                self.assertTrue(
                    all(z[5] == 1 for series in obs.values() for z in series)
                )
        for bias in (-3.0, 0.0, 3.0):
            self.assertEqual(a.stats(xs, responses(samples, bias=bias))[0], 1.0)
        xs = data(samples)
        probe = responses(samples)
        for i in range(16, len(probe), 24):
            for j in range(i, i + 8):
                probe[j][1][2] = 4.0
        self.assertEqual(a.stats(xs, probe), a.stats(xs, responses(samples)))

    def test_additive_completion(self):
        from itertools import combinations, product

        for rect in (True, False):
            space = product(range(6), range(10)) if rect else combinations(range(12), 2)
            grid = {(i, j): float(i + j) for i, j in space}
            cost, rows = budget.evaluate(grid, rect)
            self.assertEqual(cost, 15 if rect else 21)
            self.assertEqual(sum(r[2] for r in rows), len(grid))
            self.assertEqual(max(r[1] for r in rows), 0)
            seen = budget.reveal(grid, (0, 1), rect)
            self.assertNotIn((2, 3), seen)
            self.assertEqual(budget.predict(seen, (0, 1), (2, 3), rect), 5)
            with self.assertRaises(ValueError):
                budget.predict(seen, (0, 1), (0, 1), rect)
            del grid[2, 3]
            with self.assertRaises(ValueError):
                budget.evaluate(grid, rect)

    def test_rerank(self):
        wide = [0, 4, 5, 8, 17, 21, 22, 25]
        candidates = n.candidates(wide[1:-1])
        profiles = {
            tuple(pair): [[1.0, 0.0, 0.0, 0, 0]] * 24 for pair in candidates.values()
        }
        first = min(profiles)
        last = max(profiles)
        profiles[last] = [[2.0, 0.0, 0.0, 0, 0]] * 24
        self.assertEqual(numeric.ranks(profiles, 0, -1, 6), {last: 924})
        self.assertEqual(numeric.ranks(profiles, 1, 1, 11), {first: 12})
        self.assertTrue(numeric.robustness(profiles))
        samples = cases()[: a.N]
        lines = report.measurements(
            data(samples),
            {
                "right": responses(samples),
                "alternate": responses(samples, "substitute"),
            },
        )
        self.assertTrue(any("+1.0000 to +1.0000" in l for l in lines))
        for para in "\n".join(lines).split("\n\n"):
            if para.startswith("|"):
                self.assertEqual(len({l.count("|") for l in para.splitlines()}), 1)

    def test_fixed_budget_and_distinct_choices(self):
        wide = [0, 4, 5, 8, 17, 21, 22, 25]
        pairs = a.exchanges(wide)
        self.assertEqual(len(pairs), 60)
        samples = cases()[: a.N]
        xs = data(samples)
        ref = responses(samples)
        raw = dict.fromkeys([0, a.mask(wide), *pairs], ref)
        x, y, z = list(pairs)[:3]
        raw[x] = responses(samples, strength=4.0, bias=5.0)
        raw[y] = responses(samples, strength=3.0)
        raw[z] = responses(samples, "opposite")
        plan = a.choose(wide, xs, raw)
        self.assertEqual([a.mask(plan[k]) for k in a.METHODS], [x, y, z])
        del raw[z]
        with self.assertRaises(ValueError):
            a.choose(wide, xs, raw)
        jobs = list(a.jobs())
        self.assertTrue(
            all(first.marker in second.requires for first, second in pairwise(jobs))
        )
