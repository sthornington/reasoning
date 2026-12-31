"""Synthetic checks for place-value controls, action scoring and replay inputs."""

import unittest
from itertools import product
from unittest.mock import patch

import dense_place_cases as p


def answer(q, verdict):
    return [f"{verdict} {q['card']} {q['value'] / 10:.1f}", 9, True]


def encoded(q):
    value = q["value"]
    ids = [
        1,
        17,
        q["identity"],
        int(q["above"]),
        q["other"],
        value // 10,
        value % 10,
        34,
        35,
        6566,
        1058,
    ]
    return [ids, p.n.YES if q["gold"] == "YES" else p.n.NO]


class Place(unittest.TestCase):
    def setUp(self):
        stub = patch.object(p.month, "prior", return_value=set())
        self.addCleanup(stub.stop)
        stub.start()
        self.qs = list(p.cases())

    def test_independent(self):
        self.assertEqual(self.qs, list(p.cases()))
        self.assertEqual(len(self.qs), 144)
        self.assertEqual(len({q["user"] for q in self.qs}), 144)
        self.assertEqual(len({q["card"] for q in self.qs}), 6)
        self.assertEqual({q["threshold"] for q in self.qs}, {64, 65, 66, 74, 75, 76})
        self.assertEqual(sum(q["gold"] == "YES" for q in self.qs), 72)
        self.assertEqual(
            {p.key(q) for q in self.qs},
            set(product(range(6), p.STEPS, p.SIDES, (True, False))),
        )
        with (
            patch.object(p.month, "prior", return_value={p.NAMES[0]}),
            self.assertRaises(ValueError),
        ):
            list(p.cases())

    def test_sum_shortcut(self):
        rows = []
        for q in self.qs:
            value, center = q["value"], q["threshold"]
            lines = q["user"].splitlines()
            self.assertIn(f"{center / 10:.1f}?", lines[0])
            self.assertIn(f"{q['other'] / 10:.1f}.", lines[1])
            self.assertIn(f"{value / 10:.1f}.", lines[5])
            self.assertNotEqual(value, q["other"])
            self.assertEqual(abs(value % 10 - center % 10), 2)
            whole = value // 10 - center // 10
            self.assertIn(whole, (-1, 0, 1))
            summed = sum(divmod(value, 10)) >= sum(divmod(center, 10))
            verdict = "YES" if summed == q["above"] else "NO"
            self.assertEqual(verdict != q["gold"], q["step"] in p.CONFLICT)
            rows.append(answer(q, verdict))
        r = p.assess(rows, 24)
        self.assertEqual(len(r["solved"]), 96)
        self.assertEqual(len(r["grounded"]), 144)
        self.assertEqual(len(r["groups"]), 24)
        self.assertFalse(r["sweeps"])
        self.assertFalse(r["flips"])

    def test_scoring(self):
        rows = [answer(q, q["gold"]) for q in self.qs]
        ref = p.assess(rows, 24)
        self.assertEqual(len(ref["solved"]), 144)
        self.assertEqual(len(ref["groups"]), 36)
        self.assertEqual(len(ref["sweeps"]), 24)
        self.assertEqual(len(ref["answered"]), 72)
        q = self.qs[0]
        i, d, s, a = p.key(q)
        rows[0] = answer(q, "YES")
        hit = p.assess(rows, 24)
        self.assertEqual(ref["sweeps"] - hit["sweeps"], {(i, s, a)})
        self.assertEqual(ref["groups"] - hit["groups"], {(i, d)})
        self.assertEqual(hit["flips"], {(i, d, a)})
        self.assertEqual(hit["grounded"], ref["grounded"])
        for change in ({"card": "000"}, {"value": q["other"]}):
            rows[0] = answer({**q, **change}, q["gold"])
            bad = p.assess(rows, 24)
            self.assertEqual(ref["grounded"] - bad["grounded"], {p.key(q)})
            self.assertEqual(bad["solved"], hit["solved"])
            self.assertFalse(bad["flips"])
        rows[0][2] = False
        self.assertEqual(len(p.assess(rows, 24)["answered"]), 71)
        rows[0][1] = 25
        with self.assertRaises(ValueError):
            p.assess(rows, 24)
        with self.assertRaises(ValueError):
            p.assess(rows[1:], 24)

    def test_token_alignment(self):
        data = list(map(encoded, self.qs))
        self.assertEqual(p.validate(data), data)
        for ids, _ in data:
            ids[5], ids[6] = ids[6], ids[5]
        with self.assertRaises(ValueError):
            p.validate(data)
        data = list(map(encoded, self.qs))
        data[0][0][2] += 1000
        with self.assertRaises(ValueError):
            p.validate(data)
        data = list(map(encoded, self.qs))
        data[0][1] = p.n.YES
        with self.assertRaises(ValueError):
            p.validate(data)
