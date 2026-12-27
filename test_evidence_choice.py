import unittest
from unittest.mock import AsyncMock, patch

import evidence_choice as e


def dummy():
    return {
        key: {"month": key, "magnitude": 7.0, "id": "mock"}
        for key in e.task.MONTHS.values()
    }


class EvidenceChoice(unittest.IsolatedAsyncioTestCase):
    def test_missing(self):
        catalog = dummy()
        self.assertEqual(len({q["uid"] for q in e.questions()}), 96)
        for q in e.questions():
            actions = [[kind, e.keys(q)[kind], 3] for kind in e.NEEDS[q["need"]]]
            _, text = e.prompt(q, [], catalog)
            self.assertEqual("Catalog card" in text, "facts" not in e.NEEDS[q["need"]])
            self.assertEqual("USGS" in text, "web" not in e.NEEDS[q["need"]])
            final = [
                "answer",
                ("YES" if q["above"] else "NO") + " " + q["card"] + " 7.0",
                7,
            ]
            result = e.score(q, [*actions, final], catalog, 24)
            self.assertTrue(result["minimal"] and result["correct"] and result["first"])
            if actions:
                self.assertFalse(e.score(q, [final], catalog, 24)["correct"])
            final[1] = final[1][:-3] + "6.9"
            self.assertFalse(e.score(q, [*actions, final], catalog, 24)["correct"])

    def test_overuse(self):
        q = e.questions()[-1]
        turns = [["facts", q["name"], 5], ["answer", "NO " + q["card"] + " 7.0", 6]]
        result = e.score(q, turns, dummy(), 24)
        self.assertTrue(result["correct"])
        self.assertFalse(result["minimal"])
        self.assertFalse(result["first"])
        self.assertRaises(ValueError, e.score, q, turns[:1], dummy(), 24)
        self.assertRaises(ValueError, e.score, q, turns, dummy(), 4)
        self.assertEqual(e.parse("WEB 2099-12", True), ["invalid", ""])
        self.assertEqual(e.parse("FACT " + q["name"], False), ["cutoff", ""])

    async def test_no_forced_calls(self):
        call = AsyncMock()

        class Empty:
            def generate(self, items, limit):
                return [("", limit, False)] * len(items)

        rows = await e.assess(Empty(), call, "direct", dummy())
        call.assert_not_awaited()
        self.assertEqual(len(rows), 96)
        self.assertTrue(all(r["actions"] == [["cutoff", "", 24]] for r in rows))

    def test_long_student(self):
        with patch.object(e.pr, "Portable") as portable, patch.object(e, "rev") as rev:
            rev.path_for.return_value.__truediv__.return_value.read_text.return_value = "test"
            for mode in e.pr.MODES:
                portable.return_value.generate.return_value = [("ok", 3, True)]
                client = portable.return_value.client
                client.tokens.return_value = [1, 17, 34, 35, 6566, 1058]
                model = e.Student(client, mode)
                self.assertEqual(model.generate([("s", "q")], 24), [("ok", 4, True)])
                self.assertEqual(
                    model.engine.ids["s", "q"][-1],
                    34 if mode == "deliberating" else 1058,
                )
