import asyncio
import unittest
from types import SimpleNamespace

import rule_station as s

d = s.d


def responses(book):
    pairs = {}
    for q in d.panel(book):
        history = []
        for tool in d.e.NEEDS[q["need"]]:
            key = d.e.keys(q)[tool]
            pairs[d.render(q, book, history)] = (
                "FACT " if tool == "facts" else "WEB "
            ) + key
            history.append((tool, key))
        value = book.catalog[q["month"]]["magnitude"]
        verdict = "YES" if (value >= q["threshold"]) == q["above"] else "NO"
        pairs[d.render(q, book, history)] = f"{verdict} {q['card']} {value}"
    return pairs


class Station(unittest.TestCase):
    def test_independent_draw(self):
        book = d.book(517)
        self.assertEqual(d.seal(book), d.seal(d.book(517)))
        self.assertNotEqual(d.seal(book), d.seal(d.book(518)))
        self.assertEqual(len(responses(book)), 312)
        ties = [
            q
            for q in d.panel(book)
            if q["threshold"] == book.catalog[q["month"]]["magnitude"]
        ]
        self.assertEqual(len(ties), 24)
        self.assertEqual(sum(d.e.target(q, book.catalog) == "YES" for q in ties), 12)
        for q in d.panel(book):
            rendered = d.render(q, book, [])[1]
            self.assertEqual(
                book.facts[q["name"]] in rendered, "facts" not in d.e.NEEDS[q["need"]]
            )
            self.assertEqual(
                book.web[q["month"]] in rendered, "web" not in d.e.NEEDS[q["need"]]
            )

    def test_verified_trajectory(self):
        book = d.book(528)
        oracle = responses(book)

        async def lookup(tool, **kwargs):
            return {
                "text": book.facts[kwargs["station"]]
                if tool == "station_entry"
                else book.web[kwargs["month"]]
            }

        engine = SimpleNamespace(
            generate=lambda prompts, limit: [(oracle[q], 7, True) for q in prompts]
        )
        for mode in s.MODES:
            data = asyncio.run(s.evaluate(engine, mode, book, lookup))
            metrics = s.score(data, mode, book)
            self.assertTrue(all(len(group) == n for n, group in metrics.values()))
            self.assertEqual(sum(len(r["sources"]) for r in data["rows"]), 168)
            first = next(r for r in data["rows"] if r["sources"])
            first["sources"][0] = "different"
            self.assertRaises(ValueError, s.score, data, mode, book)

    def test_rejected_stale_evidence_and_budget(self):
        book = d.book(33)

        async def stale(*args, **kwargs):
            return {"text": "changed"}

        with self.assertRaises(ValueError):
            asyncio.run(d.lookup(book, stale, "facts", book.TOPICS[0]))
        wrong = SimpleNamespace(
            generate=lambda prompts, limit: (
                [("YES 123 20", limit + 1, True)] * len(prompts)
            )
        )
        data = asyncio.run(s.evaluate(wrong, "direct", book, stale))
        self.assertRaises(ValueError, s.score, data, "direct", book)
        self.assertRaises(ValueError, s.marker, s.CONTROL, "deliberating")

    def test_coverage_and_groups(self):
        import campaign
        import rule_station_report as report

        sequence = [j.marker for j in campaign.sequence_jobs()]
        jobs = [s.preparation(), *s.jobs("direct"), *s.jobs("deliberating")]
        self.assertEqual(len({j.marker for j in jobs}), 14)
        for j in jobs:
            self.assertEqual(sequence.count(j.marker), 1)
            for dep in j.requires:
                self.assertLess(sequence.index(dep), sequence.index(j.marker))
        groups = [{i, i + 6} for i in range(6)]
        self.assertEqual(report.comparison(groups, {0, 1}, {0, 6, 3}), (2, 1, 2, 1, 3))
        self.assertRaises(ValueError, report.comparison, groups, {12}, set())
