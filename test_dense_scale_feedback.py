"""Supplied histories cannot depend on which order must be inferred."""

from unittest import TestCase
from unittest.mock import Mock

import dense_scale_game_feedback as f


class FeedbackTest(TestCase):
    def test_twins(self):
        panel = [("KLM", "312", t) for t in ("132", "312")]
        a, b = map(f.prefix, panel)
        self.assertEqual(a[:2], b[:2])
        self.assertNotEqual(a[2], b[2])
        engine = Mock()
        engine.generate.return_value = [("LKM", 6, True), ("K L M", 7, True)]
        rows = f.supplied(engine, panel)
        engine.generate.assert_called_once_with([a[2], b[2]], 768)
        doc = {"games": rows, "calls": [[1.0, [[6, "closed"], [7, "closed"]]]]}
        self.assertEqual(
            f.validate(panel, f.GIVEN, doc), ({0}, set(), {0, 1}, {0}, {0, 1})
        )
        self.assertRaises(ValueError, f.validate, panel, f.FREE, doc)
        rows[0]["moves"] = "LK"
        rows[0]["history"] = "Test L lit lamp 1.\nTest K lit lamp 3.\n"
        self.assertRaises(ValueError, f.validate, panel, f.GIVEN, doc)

    def test_rollback(self):
        tasks = list(f.jobs())
        self.assertEqual(len(tasks), len({j.marker for j in tasks}))
        self.assertEqual(tasks[-1].marker, f.marker(f.RESET))
        self.assertTrue(all(a.marker in tasks[-1].requires for a in tasks[:-1]))
        record = {
            c: {"games": [], "calls": [[0.5, [[4, "early"]]]]}
            for c in (f.FREE, f.GIVEN)
        }
        key = f.signature(record)
        record[f.FREE]["calls"][0][0] = 2.0
        self.assertEqual(f.signature(record), key)
        record[f.GIVEN]["calls"][0][1][0][0] = 5
        self.assertNotEqual(f.signature(record), key)
