import unittest

import dense_reply_audit as a
import dense_resident_capture as c


class AnswerFormat(unittest.TestCase):
    def test_whole_match(self):
        for text, expected in [
            (" YES ", ("strict", "YES")),
            ("No!", ("plain", "NO")),
            ("Response: YES", ("response", "YES")),
            ("Answer: no.", ("answer", "NO")),
            ("**Yes**", ("decorated", "YES")),
            ("\\boxed{NO}", ("decorated", "NO")),
            ("NO. Or YES.", ("both", "")),
            ("Testing no conversion", ("prose", "")),
            ("Not yet", ("other", "")),
            ("", ("empty", "")),
        ]:
            self.assertEqual(a.category(text, True, True), expected)
        self.assertEqual(a.category("YES", False, True), ("timeout", ""))
        self.assertEqual(a.category("YES", True, False), ("no-close", ""))

    def test_replay(self):
        source = [["NO", 15, True], ["", 10, True], ["", 768, False]]
        rows = [
            ["strict", "NO", 15, True],
            ["response", "YES", 10, True],
            ["timeout", "", 768, False],
        ]
        a.verify(rows, source)
        for bad in [
            rows[:-1],
            list(reversed(rows)),
            [rows[0], ["prose", "YES", 10, True], rows[2]],
            [rows[0], ["strict", "YES", 10, True], rows[2]],
        ]:
            with self.assertRaises(ValueError):
                a.verify(bad, source)

    def test_dependencies(self):
        for k in a.ORDER:
            self.assertEqual(a.job(k).requires, (a.v.marker(k),))
        self.assertIn(c.prior.marker(c.prior.RESET, True), c.job().requires)
        self.assertNotEqual(c.pad(), c.f.path(c.f.POST, True))

    def test_missing_close_is_not_a_choice(self):
        import dense_reply_report as r

        items = [r.h.t.c.Item("lookup", "", True)] * 4
        rows = [
            ["plain", "YES", 2, True],
            ["response", "NO", 4, True],
            ["no-close", "", 3, True],
            ["timeout", "", 768, False],
        ]
        teachers = [["YES", 3, True, True]] * 4
        self.assertEqual(
            r.comparison(items, rows, teachers)[0], ("all", 4, 2, 1, 1, 2, 3, 0)
        )
