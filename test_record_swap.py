import json
import unittest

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
            self.assertEqual(
                (v["minimal"], len(v["all"]), len(v["flip"]), len(v["stable"])),
                (96, 12, 24, 24),
            )
        # Keep the answer from the wrong edition despite retrieving the correct card.
        outputs[1][0]["actions"][-1] = outputs[0][0]["actions"][-1]
        row = s.metrics(outputs, self.catalog)["both"]
        self.assertEqual(
            (row["minimal"], len(row["all"]), len(row["flip"])), (95, 11, 23)
        )
        self.assertRaises(ValueError, s.metrics, outputs[:1], self.catalog)
