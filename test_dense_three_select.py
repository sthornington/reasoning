import struct
import unittest
from itertools import product
from types import SimpleNamespace

import numpy as np

import dense_three_select_report as r

f, t = r.fit, r.study


class RecordChoice(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8284)
        self.keys = list(
            product(
                ["parcel", "route"],
                range(4),
                *(range(2) for _ in range(4)),
                ("word", "ab", "ba"),
            )
        )
        self.rng.shuffle(self.keys)
        self.v = self.rng.choice([-1.0, -0.5, 0.0, 0.75, 1.0], size=len(self.keys))

    def test_teacher_factors(self):
        target = f.targets(self.keys, self.v)
        _, sign, other, _ = f.maths.parent.tangent.layout(self.keys)
        np.testing.assert_array_equal(f.product(target), self.v * sign)
        target[:, 3] *= -1
        numeric = [k[0] == "parcel" for k in self.keys]
        swapped = np.where(numeric, self.v[other], self.v)
        np.testing.assert_array_equal(f.product(target), sign * swapped)
        self.v[0] = np.nan
        with self.assertRaises(ValueError):
            f.targets(self.keys, self.v)

    def test_single_input(self):
        d, n = 14, len(self.keys)
        x = self.rng.normal(size=(4, n, d))
        h = self.rng.normal(size=(4, n, 8))
        g = self.rng.normal(size=(2, d))
        w = self.rng.normal(size=(d, 8))
        args = x, h, w, g, self.keys, self.v
        held = f.crossfit(*args)
        first = np.array([k[1] == 0 for k in self.keys])
        self.v[first] *= -1
        j = np.flatnonzero(first)[0]
        x[:, j] *= -2.0
        h[:, j] += 1
        new = f.crossfit(*args)
        first[j] = False
        for a in f.METHODS:
            np.testing.assert_array_equal(held[a][:, first], new[a][:, first])
        self.assertFalse(np.array_equal(held[f.ONLY], new[f.ONLY]))

    def test_projection_file(self):
        d = 21
        before = b"prefix" + struct.pack("<ii", 4, 4) + bytes(32 * d)
        w = self.rng.normal(size=(5, d)).astype("<f4")
        by_arm = f.packed(before, w.tobytes(), d)
        for a, raw in by_arm.items():
            alone = a == f.ONLY
            self.assertEqual(
                struct.unpack_from("<ii", raw, 6), (5, 0) if alone else (4, 9)
            )
            self.assertEqual(len(raw) - len(before), (-12 if alone else 20) * d)
            self.assertTrue(raw.startswith(b"prefix"))
            got = np.frombuffer(raw[-20 * d :], "<f4").reshape(5, d)
            expected = w.copy()
            expected[3] *= {f.NONE: 0, f.WRONG: -1}.get(a, 1)
            np.testing.assert_array_equal(expected, got)
        with self.assertRaises(ValueError):
            f.packed(before, w.tobytes()[:-1], d)

    def test_relevant_change(self):
        p = t.trial.WORDS[0]
        data = r.paired.words.data
        qs = data.questions()[data.section(p)]
        idx = data.prior.pairs(qs)
        seq = [None] * len(qs)
        for (_, _, x, y, q, rule, code), i in idx.items():
            seq[i] = (2 * (x, y)[q] - 1) * (2 * rule - 1) * (-1 if code == "ba" else 1)

        def get(p, a):
            return None, [
                x * {f.ONLY: 1, f.PLUS: 1, f.NONE: 0, f.WRONG: -1}[a] for x in seq
            ]

        rows = r.contrasts(SimpleNamespace(checked=get), p, qs)
        self.assertEqual(len(rows), 20)
        for line in rows[::5]:
            self.assertIn("| choice term | 2.00000 | 0.00000 | 192 |", line)

    def test_whole_scenario_retention(self):
        a = {("parcel", i, 0) for i in range(8)}
        b = {("parcel", i, 1) for i in range(8)}
        t = {("route", 0, 0)}
        self.assertEqual(
            r.matched(t, a | b, a | t, "parcel"), [16, 8, 0, 8, 0, 8, 0, 8, 8, 8, 8, 0]
        )
        self.assertEqual(
            r.matched(a, a | b, a | b), [16, 16, 8, 16, 0, 8, 0, 8, 8, 8, 8, 0]
        )
        self.assertEqual(r.matched(a, b, a | b)[5:], [8, 8, 0, 0, 0, 0, 0])
        self.assertEqual(r.matched(a | t, b, a | t)[5:8], [0, 9, -9])
        with self.assertRaises(ValueError):
            r.matched(set(), {("parcel", 8, 0)}, {("parcel", 8, 0)})

    def test_native_check(self):
        v = {f.FULL: [2.0], f.ONLY: [1.0], f.PLUS: [3.0], f.NONE: [2.3], f.WRONG: [1.6]}
        stub = SimpleNamespace(checked=lambda p, a: (None, v[a]))
        self.assertLess(t.check_signals(stub, "x"), 1.0e-6)
        v[f.WRONG][0] *= -1
        with self.assertRaises(ValueError):
            t.check_signals(stub, "x")
        for k in f.runner.KINDS:
            src = f.runner.program(k)
            self.assertIn("b.value=float(b.selection(0))", src)
            self.assertIn("b.value+=float(b.selection(8))", src)
            self.assertNotIn("b.selection(0)", f.runner.base.program(k))

    def test_scheduler(self):
        jobs = [
            *t.native_jobs(),
            *t.words(),
            *t.jobs(),
            *t.transfer(t.trial.REPLAY),
            *t.transfer(t.trial.TOOLS),
        ]
        self.assertEqual(len(jobs), 95)
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        binary = f.runner.native(f.runner.LOGIC)
        for j in t.words():
            p, c, a = j.command[-3:]
            self.assertIn(f.marker(c), j.requires)
            self.assertEqual(t.stage(p, c).runner.EXE, binary.EXE)
            self.assertEqual(t.stage(p, c).fit.head(a), f.head(c, a))
            self.assertEqual(t.stage(p, c).marker(p, a), j.marker)
        for j in t.jobs():
            p, c, a = j.command[-3:]
            z = t.fresh.stage(p, c)
            self.assertEqual(z.runner.EXE, binary.EXE)
            self.assertIn(t.earlier.fresh.marker(p, c, f.RESET), j.requires)
            self.assertEqual(z.marker(p, a), j.marker)
            self.assertNotEqual(t.earlier.fresh.stage(p, c).runner.EXE, binary.EXE)
        self.assertEqual(
            t.engine(c).experiment().stage(t.trial.REPLAY).runner.EXE, binary.EXE
        )
        self.assertIs(t.engine(c).experiment().runner, f.runner)


if __name__ == "__main__":
    unittest.main()
