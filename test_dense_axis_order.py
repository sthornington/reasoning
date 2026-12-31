"""Independent checks for matched comparisons and equal-size placement choices."""

import unittest
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import dense_axis_report as r
import dense_operand_axis_report as axes

t, o, f, g, a = r.t, r.o, r.f, r.g, r.a
WIDE = [0, 4, 5, 8, 17, 21, 22, 25]


def cases():
    with patch.object(a.u.t.v.t.search.season.b, "load") as load:
        load.return_value.TOPICS = []
        return list(o.cases())


def tokens(q):
    i, _, _, pos, _, above = q["key"]
    values = [q["value"], q["other"]]
    return [
        1,
        17,
        i,
        int(above),
        q["threshold"],
        int(pos == "last"),
        *(values if pos == "first" else values[::-1]),
        34,
        35,
        6566,
        1058,
    ]


def ideal(items):
    prompts, index = o.distinct(items)
    result = [None] * len(prompts)
    for q, j in zip(items, index, strict=True):
        result[j] = [f"{q['gold']} {q['card']} {q['value'] / 10:.1f}", 6, True]
    return result, index


class Axis(unittest.TestCase):
    def test_equal_numeric_changes(self):
        qs = cases()
        xs = list(map(tokens, qs))
        o.validate(qs, xs)
        xs[0][6] += 1
        with self.assertRaises(ValueError):
            o.validate(qs, xs)
        with self.assertRaises(ValueError):
            o.validate(qs[:-1], xs[:-1])

    def test_shared_midpoint(self):
        qs = cases()
        rows, index = ideal(qs)
        self.assertEqual(Counter(Counter(index).values()), {1: 256, 2: 128})
        self.assertEqual(list(map(len, o.assess(qs, rows))), [384, 384, 0, 64, 128])
        repeated = next(k for k, v in Counter(index).items() if v == 2)
        text = rows[repeated][0].split()
        text[0] = "NO" if text[0] == "YES" else "YES"
        rows[repeated][0] = " ".join(text)
        hits, _, _, groups, matched = o.assess(qs, rows)
        self.assertEqual((len(hits), len(groups)), (383, 62))
        self.assertEqual(
            sum(item[2] for v in matched.values() for item in v.values()), 2
        )

    def test_citation_pairs(self):
        qs = cases()
        rows, index = ideal(qs)
        for q, j in zip(qs, index, strict=True):
            rows[j][0] = f"{q['gold']} {q['card']} {q['other'] / 10:.1f}"

        def group():
            entries, extra = r.breakdown(qs, rows)
            counts, shared = r.comparison(o.assess(qs, rows)[4], extra, 0, "first")
            return entries, counts, shared

        entries, counts, shared = group()
        self.assertEqual((counts[0][4], counts[1][4], shared[0]), (32, 32, 0))
        rows[0][0] = "YES 000 6.3"
        entries, counts, shared = group()
        self.assertTrue(entries[0][5])
        self.assertEqual(sum(x[4] for x in counts), 63)
        self.assertFalse(entries[0][4])

    def test_repetition(self):
        qs = cases()
        rows, _ = ideal(qs)
        runs = {
            k: {"outputs": deepcopy(rows), "tokens": 6 * len(rows), "seconds": 1.0}
            for k in t.e.ORDERS
        }
        score = t.order_score(qs, runs, rows)
        cfg = {"owner": "dual", "parameters": 2, "bytes": 2}
        data = {"order": runs, "buffers": {"model": 1.0}}
        with patch.object(o, "cases", return_value=qs):
            lines = r.orders({"dual": (cfg, data, {"order": score})})
        for para in "\n".join(lines).split("\n\n"):
            if para.startswith("|"):
                self.assertEqual(len({v.count("|") for v in para.splitlines()}), 1)
        with self.assertRaises(ValueError):
            t.order_score(qs, runs, rows[1:])
        runs["reverse"]["outputs"][0][0] = "X"
        with self.assertRaises(ValueError):
            t.order_score(qs, runs)

    def test_worst_condition(self):
        changes = a.exchanges(WIDE)
        scores = dict.fromkeys([0, a.mask(WIDE), *changes], [2] * 6)
        x, y, z = list(changes)[:3]
        scores[x] = [0, 0, 0, 0, 0, 3]
        scores[y] = [1] * 6
        scores[z] = [1, 1, 1, 1, 1, 0]
        best = g.choose(WIDE, scores)
        self.assertEqual(a.mask(best), z)
        alias = f.owners(WIDE, dict.fromkeys(f.RULES, best), {})
        self.assertEqual(set(alias.values()), {f.RULES[0]})
        alias = f.owners(
            WIDE,
            dict.fromkeys(f.RULES, best),
            {"earlier": {"owner": "first", "layers": best}},
        )
        self.assertEqual(set(alias.values()), {"first"})
        del scores[x]
        with self.assertRaises(ValueError):
            g.choose(WIDE, scores)

    def test_subset_stability(self):
        exchanges = {3: (0, 13), 4: (17, 12)}
        profiles = {3: [[0, 0]] * 8, 4: [[1, 1]] + [[-2, 1]] * 7}
        values = axes.rank_subsets(profiles, exchanges, (3, 3))
        self.assertEqual(sum(row[1] for row in values), 255)
        self.assertEqual(values[0], (1, 8, 7, 8, 7))
        self.assertEqual(values[3], (4, 70, 70, 70, 70))
        with self.assertRaises(ValueError):
            axes.rank_subsets(profiles, exchanges, (4, 3))

    def test_work(self):
        jobs = [*g.jobs(), *f.jobs(), *t.jobs(), *r.card.panel.axis_jobs()]
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        for job in t.jobs():
            if job.marker in [t.marker(k) for k in f.RULES]:
                self.assertIn(f.TEST, job.requires)
        self.assertEqual(r.card.panel.catalog(r.card.panel.AXIS_RESET), (t.e, t.u.D))
