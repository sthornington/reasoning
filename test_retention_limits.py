"""Check pairs crossing a deadline and exact treatment of incomplete replies."""

import unittest

from retention_limits import breakdown


class RetentionLimits(unittest.TestCase):
    def test_hard_and_soft_misses(self):
        def pair(i, a, b):
            return [
                {
                    "uid": f"{i}-{j}",
                    "done": v != "cut",
                    "correct": v == "hit",
                    "length": 191 if i == "a" else 192 if v != "cut" else 768,
                }
                for j, v in enumerate((a, b))
            ]

        rows = (
            pair("a", "hit", "hit")
            + pair("b", "hit", "hit")
            + pair("c", "cut", "hit")
            + pair("d", "cut", "cut")
            + pair("e", "miss", "hit")
            + pair("f", "miss", "cut")
            + pair("g", "miss", "miss")
        )
        by, loss = breakdown(rows[::-1], set("abcdef"))
        self.assertEqual(by[192], {"a"})
        self.assertEqual(by[384], {"a", "b"})
        self.assertEqual(loss, {"time": {"c", "d"}, "wrong": {"e"}, "both": {"f"}})
        self.assertRaises(ValueError, breakdown, rows[:-1], set("abcdef"))
        self.assertRaises(ValueError, breakdown, rows + rows[:1], set("abcdef"))
        rows[0]["length"] = 768
        self.assertRaises(ValueError, breakdown, rows, set("abcdef"))

    def test_chart_uses_the_same_teacher_pairs(self):
        from publish import retention_chart

        title = "| Student | 192 | 384 | 576 | 768 | Kept | Time | Wrong | Both | Ceiling | Games /24 |"
        a = "| Native · First 3.22B export | 0 | 4 | 23 | 41 | 41 | 46 | 6 | 3 | 87 | 0 |"
        b = "| Q4 · Mixed · 3072 | 0 | 1 | 3 | 5 | 4 | 64 | 15 | 13 | 68 | 0 |"
        page = retention_chart(f"{title}\n{a}\n{b}")
        self.assertIn("96 pairs", page)
        self.assertIn("<strong>41</strong><strong>46</strong><strong>9</strong>", page)
        self.assertIn("<strong>4</strong><strong>64</strong><strong>28</strong>", page)
        self.assertEqual(retention_chart(""), "")
        self.assertRaises(ValueError, retention_chart, f"{title}\n{a}\n{a}")
        self.assertRaises(
            ValueError, retention_chart, "\n".join((title, a, b.replace("15", "14")))
        )

    def test_dispatch_snapshot_omits_private_labels(self):
        from publish import dispatch_line

        state = {
            "current": "matched-core-deliberating",
            "complete": 454,
            "eligible": 321,
            "waiting": 1085,
            "time": "2026-12-27T11:18:10-05:00",
        }
        html = dispatch_line(state)
        self.assertIn("3.22B Q4", html)
        self.assertIn("321 eligible", html)
        self.assertNotIn("matched-core", html)
        state["current"] = "<private>"
        self.assertNotIn("private", dispatch_line(state))
        state["eligible"] = -1
        with self.assertRaises(ValueError):
            dispatch_line(state)
