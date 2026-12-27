import json
import unittest
from unittest.mock import patch

import held_rules as r
import held_sources as h

c, e = h.cards, h.e


class NewRecords(unittest.IsolatedAsyncioTestCase):
    async def test_interaction(self):
        book = {
            month: {
                "month": month,
                "magnitude": 6.9 + (i % 2) * 0.2,
                "id": "test" + str(i),
            }
            for i, month in enumerate(c.MONTHS.values())
        }
        expected = {}
        for q in h.questions():
            actions = [(k, e.keys(q)[k]) for k in e.NEEDS[q["need"]]]
            for i in range(len(actions) + 1):
                inputs = e.prompt(q, actions[:i], book, c)
                if i < len(actions):
                    kind, key = actions[i]
                    response = ("WEB" if kind == "web" else "FACT") + " " + key
                else:
                    response = f"{e.target(q, book)} {q['card']} {book[q['month']]['magnitude']}"
                expected[inputs] = response
        calls = []

        async def call(tool, **kwargs):
            calls.append(tool)
            if tool == "lookup_card":
                return json.loads(c.lookup_card(kwargs["exhibit"]))
            self.assertEqual(tool, "peak_event")
            return book[kwargs["month"]]

        class Engine:
            def generate(self, inputs, budget):
                return [(expected[u], 10, True) for u in inputs]

        rows = await e.assess(Engine(), call, "direct", book, h.questions(), c)
        self.assertEqual(len(rows), 96)
        self.assertEqual(calls.count("peak_event"), 48)
        self.assertEqual(calls.count("lookup_card"), 48)
        with patch.object(h, "read", return_value=book):
            measures = h.score_rows(rows, "direct")
            self.assertTrue(all(v["minimal"] for v in measures))
            rows[0]["actions"].pop(0)
            self.assertFalse(h.score_rows(rows, "direct")[0]["correct"])
            rows[0]["uid"] = "wrong"
            self.assertRaises(ValueError, h.score_rows, rows, "direct")

    def test_reject_foreign(self):
        for kind, key in (
            ("WEB", next(iter(e.task.MONTHS.values()))),
            ("FACT", e.task.TOPICS[0]),
        ):
            self.assertEqual(e.parse(kind + " " + key, True, c), ["invalid", ""])
        self.assertRaises(ValueError, c.lookup_card, "not a record")
        plans = [h.order.positions(k, {}) for k in h.order.RANDOM]
        self.assertNotEqual(*plans)
        self.assertTrue(all(len(set(row)) == 19 for row in plans))

    def test_unseen(self):
        rows = [
            {"uid": q.uid, "answer": q.gold, "tokens": 2, "done": True}
            for q in r.items()
        ]
        hits, solved, maps, cut = r.score(rows, "direct")
        self.assertEqual((hits, len(solved), len(maps), cut), (288, 48, 16, 0))
        for j in (1, 13):
            rows[j].update(answer="", done=False, tokens=24)
        _, solved, maps, cut = r.score(rows, "direct")
        self.assertEqual((len(solved), len(maps), cut), (46, 15, 2))
        rows[1]["tokens"] = 25
        self.assertRaises(ValueError, r.score, rows, "direct")

    def test_dependencies(self):
        jobs = [*h.jobs(), *r.jobs()]
        self.assertEqual(len(jobs), len({j.marker for j in jobs}))
        for k in h.MODELS:
            if k == "teacher":
                continue
            for mode in e.pr.MODES:
                rule = next(j for j in jobs if j.marker == r.marker(k, mode))
                self.assertIn(h.marker(k, mode), rule.requires)
                if k in h.order.RANDOM:
                    trial = next(j for j in jobs if j.marker == h.marker(k, mode))
                    self.assertIn(h.order.RANDOM_DONE, trial.requires)
