import json
import unittest
from collections import Counter

import paired_evidence as p
from swapped_catalog import HIGH


class CardPairs(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.catalog = {
            f"2023-{m:02d}": {
                "month": f"2023-{m:02d}",
                "magnitude": 7.2 if m in HIGH else 7.1,
                "id": str(m),
            }
            for m in range(1, 13)
        }

    def test_groups(self):
        self.assertTrue(p.design(self.catalog))
        qs = p.questions()
        self.assertEqual(
            Counter(q["need"] for q in qs), {"web": 48, "read": 96, "both": 24}
        )
        cases = {
            (q["group"], q["name"], q["card_order"], q["web_order"]): q
            for q in qs
            if q["need"] == "read"
        }
        self.assertEqual(len(cases), 96)
        for (g, name, i, j), q in cases.items():
            first, other, read = [
                p.render(cases[g, name, a, b], [], self.catalog)[1].splitlines()
                for a, b in ((i, j), (1 - i, j), (i, 1 - j))
            ]
            self.assertEqual(first[1:3], other[1:3][::-1])
            self.assertEqual(first[3:], other[3:])
            self.assertEqual(first[:3], read[:3])
            self.assertEqual(first[3:5], read[3:5][::-1])
            othername = next(k for k in q["names"] if k != name)
            opposite = cases[g, othername, i, j]
            self.assertNotEqual(
                p.e.target(q, self.catalog), p.e.target(opposite, self.catalog)
            )
            self.assertEqual(
                first[1:], p.render(opposite, [], self.catalog)[1].splitlines()[1:]
            )
        self.catalog["2023-01"]["magnitude"] = 7.1
        self.assertRaises(ValueError, p.design, self.catalog)

    async def test_correct_and_spurious_calls(self):
        responses = {}
        for q in p.questions():
            acts = [(k, p.e.keys(q)[k]) for k in p.e.NEEDS[q["need"]]]
            for i in range(len(acts) + 1):
                inputs = p.render(q, acts[:i], self.catalog)
                self.assertNotIn(inputs, responses)
                if i < len(acts):
                    k, arg = acts[i]
                    value = ("FACT " if k == "facts" else "WEB ") + arg
                else:
                    value = f"{p.e.target(q, self.catalog)} {q['card']} {self.catalog[q['month']]['magnitude']}"
                responses[inputs] = value

        class Engine:
            def generate(self, inputs, limit):
                return [(responses[x], 12, True) for x in inputs]

        async def call(tool, **kw):
            if tool == "peak_event":
                return self.catalog[kw["month"]]
            return json.loads(p.book.paired_exhibit(**kw))

        rows = await p.e.assess(
            Engine(),
            call,
            "direct",
            self.catalog,
            p.questions(),
            p.book,
            render=p.render,
        )
        result = p.score(rows, self.catalog, "direct")
        for role, d in result.items():
            self.assertEqual(len(d["all"]), 12)
            self.assertEqual(len(d["wins"]), d["count"])
            self.assertEqual(
                d["positions"], [d["count"] // 2] * 2 if role != "both" else [0, 0]
            )
        index = next(i for i, q in enumerate(p.questions()) if q["need"] == "read")
        rows[index]["actions"].insert(0, ["facts", p.book.TOPICS[0], 4])
        changed = p.score(rows, self.catalog, "direct")["read"]
        self.assertEqual(changed["correct"], 96)
        self.assertEqual(len(changed["wins"]), 95)
        self.assertEqual(len(changed["all"]), 11)
        i = next(i for i, q in enumerate(p.questions()) if q["need"] == "both")
        self.assertEqual(result["both"]["stages"], {"web": 24, "early": 0, "other": 0})
        rows[i]["actions"].pop(1)
        partial = p.score(rows, self.catalog, "direct")["both"]
        self.assertEqual(partial["stages"], {"web": 23, "early": 1, "other": 0})
        self.assertEqual(len(partial["wins"]), 23)
        self.assertRaises(ValueError, p.score, rows[::-1], self.catalog, "direct")
        self.assertRaises(ValueError, p.book.paired_exhibit, "Unknown")
