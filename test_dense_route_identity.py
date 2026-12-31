import unittest

import dense_route_identity as t


class Identity(unittest.TestCase):
    def test_match(self):
        _, cases = t.cases()
        self.assertEqual(cases, t.cases()[1])
        self.assertEqual(len(cases), 48)
        got = {}
        for key, q, cat, ps in cases:
            got[key] = t.e.target(q, cat)
            for n in "01":
                s = ps["short" + n][1]
                self.assertNotIn("Action FACT", s)
                for arm in ("target", "other"):
                    text = ps[arm + n][1]
                    self.assertEqual(len(text), len(ps["target" + n][1]))
                    self.assertEqual(
                        "Action FACT " + q["name"] in text, arm == "target"
                    )
                    self.assertTrue(text.endswith(f"remaining: {n}. Next action?"))
                self.assertIn("Action WEB " + q["month"], s)
        for (i, z, b), v in got.items():
            self.assertNotEqual(got[i, z, not b], v)
            self.assertNotEqual(got[i, 1 - z, b], v)
        self.assertEqual(t.paired(got.keys()), (24, 24, 12))

    def test_wrong_constant_answer(self):
        _, rows = t.cases()
        fixed = [
            ["answer", "YES " + q["card"] + " " + str(s[q["month"]]["magnitude"]), 4]
            for _, q, s, _ in rows
        ]
        data = {
            "replies": dict.fromkeys(t.ORDER, fixed),
            "seconds": 1,
            "buffers": {"m": 1},
        }
        results, _ = t.summarize(data, rows)
        for val in results.values():
            self.assertEqual(val, [0, 48, 48, 24, 24, 0, 0, 0])
        data["replies"]["again"] = []
        with self.assertRaises(ValueError):
            t.summarize(data, rows)

    def test_dependencies(self):
        jobs = list(t.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 5)
        for u in jobs:
            for w in t.j.WIDTHS:
                self.assertIn(t.d.marker(w), u.requires)
            if u.command[-1] in t.b.WIDTHS:
                self.assertIn(t.b.DONE, u.requires)
