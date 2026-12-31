import unittest
from unittest.mock import patch

import dense_route_attention_report as report

a = report.t


class Attention(unittest.TestCase):
    def test_dispatch(self):
        self.assertEqual(a.MID.bit_count(), 6)
        self.assertEqual(a.GROUPS["outside"] ^ a.MID, a.ALL)
        self.assertEqual(sum(a.SINGLE.values()), a.ALL)
        self.assertEqual(len(a.ORDER), 35)
        self.assertEqual(a.ORDER[-1], "rollback")
        s = a.source(a.j.NARROW)
        self.assertIn("attn_out-", s)
        self.assertIn("tap.control.swap(t)", s)
        self.assertNotIn("tap.control.apply", s)
        self.assertIsNot(a.stage().built, a.base.built)
        self.assertNotEqual(a.stage().BUILD, a.base.BUILD)
        for job in list(a.jobs())[1:]:
            w = job.command[-1]
            self.assertIn(a.base.marker(w), job.requires)
            self.assertNotEqual(a.base.marker(w), job.marker)

    def test_exchange(self):
        w = a.j.NARROW

        def part(i):
            return bytes(4) + a.base.trace.REC.pack(0, 0, 0, 0, i, 0, 0, 0, 3, 1)

        with patch.dict(a.base.DIMS, {w: 1}):
            stride = b"".join(
                part(2) if k in ("target", "all") else part(0) for k in a.ORDER
            )
            raw = stride * (48 + len(a.base.REPEATS))
            self.assertEqual(len(a.decode(w, raw)), 48)
            for k in ("rollback", "self", "all"):
                p = a.ORDER.index(k) * len(part(0))
                with self.assertRaises(ValueError):
                    a.decode(w, raw[:p] + part(5) + raw[p + len(part(0)) :])

    def test_results(self):
        _, rows = a.a.cases()
        tests = []
        for _, q, cat, _ in rows:
            v = [1, 0, 3, -1] if a.a.e.target(q, cat) == "YES" else [0, 1, 3, -1]
            tests.append(
                {
                    k: v if k in ("target", "middle") else [v[1], v[0], 3, -1]
                    for k in a.ORDER
                }
            )
        results = {k: counts for k, *counts in report.results(rows, tests)}
        self.assertEqual(results["middle"], [0, 48, 48, 48, 0, 24, 24, 12])
        self.assertEqual(results["outside"], [1, 0, 0, 0, 0, 0, 0, 0])
