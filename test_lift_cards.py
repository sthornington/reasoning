"""Verify matching evidence, read/lookup scoring and the two replay conditions."""

import unittest
from collections import Counter

import lift_cards as c


class TestLiftCards(unittest.TestCase):
    def test_use_catalog_runtime(self):
        parent = next(c.st.jobs("direct", (c.st.INTACT,)))
        for task in c.jobs():
            self.assertEqual(task.command[:5], parent.command[:5])

    def test_reference_prompts_and_card_counts(self):
        cat = c.read(c.t.x.h.SNAPSHOT)
        base = {q["uid"]: q for q in c.t.panel()}
        prompts = set()
        for q in c.panel():
            system, query = c.render(q, [], cat)
            prompts.add((system, query))
            self.assertIn(c.e.source_text(cat, "web", q["month"], c.t.book), query)
            relevant = c.e.source_text(cat, "facts", q["name"], c.t.book)
            self.assertEqual(relevant in query, q["need"] == "read")
            for name in q["others"]:
                other = c.e.source_text(cat, "facts", name, c.t.book)
                self.assertEqual(
                    other in query, q["layout"] in ("first", "last", "unrelated")
                )
                if q["layout"] == "last":
                    self.assertLess(query.index(other), query.index(relevant))
            if q["layout"] == "first":
                self.assertEqual(
                    (system, query), c.t.render(base[q["parent"]], [], cat)
                )
        self.assertEqual(len(prompts), 120)
        self.assertEqual(
            Counter(q["parent"] for q in c.panel()).most_common(),
            [(q, 5) for q in dict.fromkeys(q["parent"] for q in c.panel())],
        )

    def test_unnecessary_call_is_not_a_success(self):
        cat = c.read(c.t.x.h.SNAPSHOT)
        records = []
        for q in c.panel():
            answer = " ".join(
                (c.e.target(q, cat), str(q["card"]), str(cat[q["month"]]["magnitude"]))
            )
            steps = [] if q["need"] == "read" else [["facts", q["name"], 4]]
            records.append(
                {"uid": q["uid"], "actions": [*steps, ["answer", answer, 11]]}
            )
        self.assertTrue(all(len(r["right"]) == 24 for r in c.score(records).values()))
        for q, rec in zip(c.panel(), records, strict=True):
            if q["layout"] == "first":
                rec["actions"].insert(0, ["web", q["month"], 7])
        results = c.score(records)
        self.assertEqual(c.by_exhibit(results), (24, 0, 12, 0))
        self.assertFalse(results["first"]["right"])
        self.assertEqual(len(results["first"]["grounded"]), 24)
        self.assertEqual(len(results["first"]["web"]), 24)
        self.assertRaises(ValueError, c.score, records[::-1])
