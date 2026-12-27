import json
import unittest

import display_trial as d
import record_swap as s
from swapped_catalog import HIGH, lookup_edition


class NewCatalog(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.catalog = {
            f"2023-{m:02d}": {
                "month": f"2023-{m:02d}",
                "magnitude": 7.2 if m in HIGH else 7.1,
                "id": str(m),
            }
            for m in range(1, 13)
        }

    async def test_decimal_guard(self):
        self.assertRaises(ValueError, s.as_decimal, self.catalog)
        key = "2023-03"
        self.catalog[key]["magnitude"] = 7
        changed = s.as_decimal(self.catalog)
        self.assertEqual(changed, self.catalog)
        self.assertIs(type(self.catalog[key]["magnitude"]), int)
        self.assertIs(type(changed[key]["magnitude"]), float)
        book = s.Directory(1, decimal=True)

        async def call(tool, month):
            return self.catalog[month]

        self.assertEqual(
            await book.evidence(call, "web", key),
            s.e.source_text(changed, "web", key, book),
        )
        self.catalog["2023-08"]["magnitude"] = 7
        self.assertRaises(ValueError, s.as_decimal, self.catalog)

    def test_rendering_scores_and_budget(self):
        self.catalog["2023-03"]["magnitude"] = 7

        def panel(j, threshold=False):
            ans = []
            for q in s.items(j):
                expected = self.catalog[q["month"]]["magnitude"]
                val = q["threshold"] if threshold and expected == 7 else float(expected)
                actions = [[k, s.e.keys(q)[k], 4] for k in s.e.NEEDS[q["need"]]]
                actions.append(
                    ["answer", f"{s.e.target(q, self.catalog)} {q['card']} {val}", 40]
                )
                ans.append({"uid": q["uid"], "actions": actions})
            return ans

        gold = [panel(j) for j in range(2)]
        self.assertRaises(ValueError, s.metrics, gold, self.catalog)
        self.assertEqual(s.metrics(gold, self.catalog, d.LONG)["read"]["minimal"], 96)
        self.assertRaises(ValueError, d.outcomes, gold, s.MODE, self.catalog)
        new = d.outcomes(gold, d.LONG, self.catalog)
        old = d.outcomes([panel(j, True) for j in range(2)], d.LONG, self.catalog)
        self.assertTrue(all(x["path"] and x["cited"] for x in new.values()))
        self.assertEqual(d.delta(old, new, True), (32, 0, 32, 32, 0, 0, 0, 32, 32))
        self.assertEqual(d.delta(old, new, False), (352, 352, 352, 0, 0, 352, 0, 0, 0))
        self.assertRaises(ValueError, d.delta, {}, new, True)
        self.assertEqual(len(list(d.jobs(d.LONG))), 7)
        self.assertEqual(len(list(d.jobs(d.DECIMAL))), 6)
        for t in d.CONTROLS:
            self.assertEqual(len(list(d.jobs(t))), 1)

    def test_prompts(self):
        self.assertEqual(len(s.items(0)), 192)
        self.assertTrue(s.verify_design(self.catalog))
        for x, y in zip(s.items(0), s.items(1), strict=True):
            self.assertEqual(x["q"], y["q"])
            self.assertNotEqual(x["month"], y["month"])
            self.assertEqual(
                s.e.target(x, self.catalog) != s.e.target(y, self.catalog),
                x["condition"] == "flip",
            )
        self.catalog["2023-01"]["magnitude"] = 7.1
        self.assertRaises(ValueError, s.verify_design, self.catalog)
        self.assertRaises(ValueError, lookup_edition, "Unknown", 0)
        self.assertRaises(ValueError, lookup_edition, "Atlas", 2)

    async def test_scoring_requires_both_editions(self):
        outputs = []
        for j, book in enumerate(s.BOOKS):
            replies = {}
            for q in s.items(j):
                actions = [(kind, s.e.keys(q)[kind]) for kind in s.e.NEEDS[q["need"]]]
                for step in range(len(actions) + 1):
                    pair = s.e.prompt(q, actions[:step], self.catalog, book)
                    if step == len(actions):
                        text = f"{s.e.target(q, self.catalog)} {q['card']} {self.catalog[q['month']]['magnitude']}"
                    else:
                        kind, key = actions[step]
                        text = ("FACT " if kind == "facts" else "WEB ") + key
                    self.assertNotIn(pair, replies)
                    replies[pair] = text

            class Engine:
                def generate(self, inputs, limit, replies=replies):
                    return [(replies[p], 10, True) for p in inputs]

            async def call(tool, **kw):
                if tool == "peak_event":
                    return self.catalog[kw["month"]]
                return json.loads(lookup_edition(**kw))

            outputs.append(
                await s.e.assess(
                    Engine(), call, "direct", self.catalog, s.items(j), book
                )
            )
        whole = s.metrics(outputs, self.catalog)
        for v in whole.values():
            self.assertEqual(v["verdicts"]["flip"], [24, 24, 24])
            self.assertEqual(v["verdicts"]["stable"], [24, 0, 24])
            self.assertEqual(
                (v["minimal"], len(v["all"]), len(v["flip"]), len(v["stable"])),
                (96, 12, 24, 24),
            )
        # Keep the answer from the wrong edition despite retrieving the correct card.
        first = outputs[0][0]["actions"][-1][1].split()[0]
        reply = outputs[1][0]["actions"][-1]
        reply[1] = first + " " + reply[1].split(" ", 1)[1]
        self.assertEqual(
            s.metrics(outputs, self.catalog)["both"]["verdicts"]["flip"], [24, 23, 23]
        )
        outputs[1][0]["actions"][-1] = outputs[0][0]["actions"][-1]
        row = s.metrics(outputs, self.catalog)["both"]
        self.assertEqual(
            (row["minimal"], len(row["all"]), len(row["flip"])), (95, 11, 23)
        )
        self.assertRaises(ValueError, s.metrics, outputs[:1], self.catalog)
