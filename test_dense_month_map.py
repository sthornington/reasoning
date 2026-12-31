"""Pairings, directed effects, layer selection and causal capture integrity."""

import unittest
from unittest.mock import patch

import dense_month_map as d

m = d.m


def dataset():
    with patch.object(m, "prior", return_value=set()):
        return list(m.cases())


def tokens(q):
    _, _, reverse, chosen, above, _ = q["key"]
    values = [q["value"], q["other"]]
    if reverse != chosen:
        values.reverse()
    return [1, 17, above, q["threshold"], chosen, reverse, *values, 34, 35, 6566, 1058]


class Month(unittest.TestCase):
    def test_pairings(self):
        qs = dataset()
        self.assertEqual(len({q["user"] for q in qs}), 1152)
        for i in range(24):
            part = qs[m.N * i : m.N * (i + 1)]
            ids = list(map(tokens, part))
            m.check(part, ids)
            for kind in m.KINDS:
                indices = m.mapping(part, kind)
                self.assertTrue(
                    all(j != k and indices[k] == j for j, k in enumerate(indices))
                )
            ids[0][2] += 1
            with self.assertRaises(ValueError):
                m.check(part, ids)

    def test_verdict_changes(self):
        data = dataset()[:48]
        base = [[1.0, -1.0] if q["gold"] == "YES" else [-1.0, 1.0] for q in data]
        for kind, expect in ((m.MONTH, 2.0), (m.ORDER, 0.0)):
            actual = [base[i] for i in m.mapping(data, kind)]
            self.assertEqual(d.contrast(data, base, actual, kind), expect)
        signal = [
            [0.0, 0.0] if q["key"][2] != q["key"][3] else v for q, v in zip(data, base)
        ]
        self.assertEqual(
            d.contrast(
                data, signal, [signal[i] for i in m.mapping(data, m.ORDER)], m.ORDER
            ),
            1.0,
        )
        bias = [
            [1.0, 0.0]
            if (q["other"] > q["value"]) == bool(q["key"][4])
            else [-1.0, 0.0]
            for q in data
        ]
        self.assertEqual(d.contrast(data, [[0.0, 0.0]] * 48, bias, m.MONTH), 0.0)

    def test_rollbacks(self):
        ids = [[1, 7, 8], [1, 2, 8]]

        def coords(k):
            return ((bytes(16) + bytes([k]) * 32) * 15) + bytes([k]) * 16

        src = coords(1) + coords(2)
        swapped = d.donors(src, ids, [1, 0])
        self.assertEqual(swapped, coords(2) + coords(1))
        self.assertEqual(d.donors(swapped, ids, [1, 0]), src)
        for raw in (src[:-1], b"X" + src[1:]):
            with self.assertRaises(ValueError):
                d.donors(raw, ids, [1, 0])
        with self.assertRaises(ValueError):
            d.donors(src, ids, [0, 1])

    def test_select(self):
        records = {k: dict.fromkeys(d.LAYERS, 0.1) for k in m.KINDS}
        records[m.ORDER][7] = -2
        records[m.ORDER][8] = records[m.ORDER][10] = 1
        records[m.MONTH][7] = 2
        self.assertEqual(d.select([records] * 8), {m.MONTH: 7, m.ORDER: 8, "weak": 0})
        x, y, z = d.jobs()
        self.assertIn(x.marker, y.requires)
        self.assertIn(y.marker, z.requires)
