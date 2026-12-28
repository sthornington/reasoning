import unittest

import action_boundary as b


class BoundaryTest(unittest.TestCase):
    def test_endpoint(self):
        bad = ["invalid", ""]
        for ids, state in [
            ([12, 2], "missing"),
            ([35, 2], "empty"),
            ([35, 9, 2], "format"),
            ([35, 9], "cut"),
            ([35, 9, 35, 2], "empty"),
        ]:
            self.assertEqual(b.category(ids, True, bad), state)
        self.assertEqual(b.category([9, 2], False, bad), "format")
        self.assertEqual(b.category([35, 9, 2], True, ["facts", "Valid"]), "parsed")

    def test_four_arms(self):
        cap = b.CAP
        cat = {month: {"magnitude": 7.0} for month in b.t.book.MONTHS.values()}
        rows = {}
        for key in b.POLICIES:
            rows[key] = [
                {
                    "uid": q["uid"],
                    "state": "parsed",
                    "length": 6,
                    "action": ["answer", f"{b.e.target(q, cat)} {q['card']} 7.0"]
                    if q["need"] == "read"
                    else ["facts", q["name"]],
                }
                for q in b.t.panel()
            ]
        for item in b.score(rows, cat).values():
            self.assertEqual((item["request"], item["read"]), (72, 24))
        rows["native"][0].update(state="cut", length=cap, action=["cutoff", ""])
        self.assertEqual(b.score(rows, cat)["native"]["cut"], 1)
        rows["closed"][0].update(rows["native"][0])
        self.assertRaises(ValueError, b.score, rows, cat)
        rows.pop("open")
        self.assertRaises(ValueError, b.score, rows, cat)
