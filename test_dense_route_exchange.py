import unittest
from unittest.mock import patch

import dense_route_exchange_report as r

t = r.t


class Transfer(unittest.TestCase):
    def test_layout(self):
        s = t.source(t.j.NARROW)
        self.assertIn("dim = 2816,", s)
        self.assertIn("tap.control.apply", s)
        self.assertEqual(len(t.ORDER), 4 + len(t.LAYERS) * 3)
        self.assertEqual(len(list(t.jobs())), 4)

    def test_rollback(self):
        w = t.j.WIDE

        def rec(x):
            return bytes(4) + t.trace.REC.pack(0, 0, 0, 0, x, 0, 0, 0, 5, 1)

        with patch.dict(t.DIMS, {w: 1}):
            one = b"".join(
                rec(2) if m == "target" or m.endswith("-full") else rec(0)
                for m in t.ORDER
            )
            full = one * (48 + len(t.REPEATS))
            self.assertEqual(len(t.decode(w, full)), 48)
            for k in ("self", "rollback", "0-full"):
                i = t.ORDER.index(k) * len(rec(0))
                with self.assertRaises(ValueError):
                    t.decode(w, full[:i] + rec(3) + full[i + len(rec(0)) :])

    def test_sign(self):
        _, rows = t.a.cases()
        responses = []
        for _, q, cat, _ in rows:
            a = [2, 0, 3, 1] if t.a.e.target(q, cat) == "YES" else [0, 2, 3, 1]
            b = [a[1], a[0], 3, 1]
            responses.append(
                {k: a if k == "target" or k.endswith("-prefix") else b for k in t.ORDER}
            )
        items = list(r.compare(rows, responses))
        self.assertEqual(items[0][1], 1)
        self.assertEqual(items[1][1], 0)
        self.assertEqual(items[2][2:], (48, 0, 48, 48, 0, 24, 24, 12))
        self.assertEqual(items[3][2:], (0, 48, 0, 0, 0, 0, 0, 0))
