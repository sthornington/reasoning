import unittest
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import dense_finish_site_report as r
import dense_finish_site_trial as t


class Native(unittest.TestCase):
    def test_complete_grid(self):
        jobs = list(t.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 4)
        self.assertTrue(all(t.m.DONE in j.requires for j in jobs))
        with self.assertRaises(ValueError):
            t.marker("all", "self")

    def test_stops(self):
        doc = {
            "rows": [{"length": 8}] * 224,
            "calls": [
                [1, [(8, "limit")] * 96 + [(8, "closed")] * 127 + [(8, "early")]]
            ],
        }
        self.assertEqual(r.outcomes(doc, 96), [127, 0, 1, 1024])
        with self.assertRaises(ValueError):
            r.outcomes(doc, 0)

    def test_pinned_layout(self):
        proc = SimpleNamespace(
            stdout=StringIO("READY\nVERIFIED"), stdin=StringIO(), wait=lambda: 0
        )
        views = {k: ({"mode": k}, ([], [], {})) for k in t.p.ORDERS}
        with patch.object(t.p, "collect", autospec=True, side_effect=[1, 2]) as calls:
            data = t.play(proc, views, {})
        self.assertEqual(list(data.values()), [1, 2])
        self.assertTrue(proc.stdin.closed)
        self.assertEqual(calls.call_count, 2)
