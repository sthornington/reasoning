"""Controls for autonomous claims, coupled comparisons and frozen deployment."""

import unittest
from collections import Counter

import numpy as np

import dense_three_compare_report as r

t, e, c = r.t, r.e, r.c


class CompareTests(unittest.TestCase):
    def test_disjoint_subjects_and_margins(self):
        rows = list(c.examples())
        self.assertEqual(len(rows), 384)
        for j in (0, 192):
            group = rows[j : j + 192]
            self.assertEqual(
                {q["index"] for q, *_ in group}, set(range(j // 16, j // 16 + 12))
            )
            self.assertEqual(
                Counter(p for q, k, a, b, p, y in group), {0: 64, 1: 64, 2: 64}
            )
            self.assertEqual(
                Counter((k, q["gold"]) for q, k, *_ in group),
                {(k, x): 48 for k in ("reading", "threshold") for x in ("YES", "NO")},
            )
            self.assertEqual(
                {abs(a - b) for q, k, a, b, p, y in group}, {1} if j == 0 else {2, 3}
            )
            for i in range(0, 192, 2):
                a, b = group[i], group[i + 1]
                self.assertNotEqual(a[0]["gold"], b[0]["gold"])
                self.assertEqual(a[2] == b[2], a[1] == "reading")
                self.assertEqual(a[3] == b[3], a[1] == "threshold")
                self.assertEqual(
                    a[0]["user"].splitlines()[1:4], b[0]["user"].splitlines()[1:4]
                )

    def test_every_command_position(self):
        for tag, n, slots in [
            ("YES", 10, [2, *range(14, 22), 22]),
            ("NO", 10, [2, *range(14, 22), 22]),
            ("FACT", 4, [0, 3, 4, 22]),
            ("WEB", 11, [1, *range(5, 14), 22]),
        ]:
            actual = [
                e.slot(tag, i, "end" if i == n - 1 else "argument" if i else "opening")
                for i in range(n)
            ]
            self.assertEqual(actual, slots)
        self.assertRaises(ValueError, e.slot, "YES", 9, "argument")

    def test_malformed_or_ambiguous_pointers(self):
        self.assertRaises(ValueError, e.locate, [1, 3, 1, 3], [1, 3])
        self.assertRaises(ValueError, e.locate, [1, 3], [9])
        self.assertEqual(e.locate([2, 7, 3, 4], [7, 3]), 1)
        d = c.f.p.DIGIT
        self.assertEqual(c.decimals([d, 1046, d + 1, 1032, d + 5, 1046, d + 9]), [0, 4])

    def test_order_antisymmetry(self):
        x = np.array([[1.0, -1.0], [-1.0, 1.0]])
        k = e.projection(x, np.array([1.0, -1.0]), 0.001)
        self.assertGreater(x[0] @ k, 0)
        self.assertAlmostEqual(x[0] @ k, -x[1] @ k)
        self.assertRaises(ValueError, e.projection, x, np.ones(3), 0.001)

    def test_generation_counts_require_both_directions(self):
        truth = [[q, 1032, 2, 3, 4, 1032, 8, 9, 10, 2] for q in [22, 23] * 4]
        rows = [(tuple(y), "") for y in truth]
        self.assertEqual(r.scores(rows, truth), [8, 2, 2, 1, 8, 8, 2, 2, 1])
        rows[0] = ((22, 2), "")
        rows[3] = ((22, *truth[3][1:]), "")
        self.assertEqual(r.scores(rows, truth), [7, 2, 1, 0, 7, 6, 1, 1, 0])
        self.assertRaises(ValueError, r.scores, rows[:-1], truth)

    def test_same_code_and_cost_for_all_variants(self):
        self.assertEqual(e.BYTES, 923660)
        self.assertEqual(e.path(e.BASE), e.path(e.RESET))
        self.assertIs(r.tools.stage().Engine.generate.__globals__["b"].vector, e.path)
        for mode in (t.MAIN, t.TOOLS):
            src = t.program(mode)
            for line in (
                "bridge.values.clear()",
                "bridge.choose(p,best)",
                't->name,"l_out-0"',
                't->name,"l_out-12"',
            ):
                self.assertEqual(src.count(line), 1)
        self.assertEqual(e.trace.stage().LAYERS, (0, 12))
        self.assertEqual(e.trace.stage().built.__defaults__, (e.trace.BUILD,))
        self.assertEqual(e.trace.stage().checked.__defaults__, (e.trace.READY,))
        self.assertEqual(t.N, 1224)


class FixedCapacityTests(unittest.TestCase):
    def test_no_other_bytes_change(self):
        import dense_three_compare_refit as edit

        parent = bytes(11280 + e.BYTES)
        head, start, stride = edit.boundaries(parent)
        source = b"1" * (stride * 3)
        gate = b"2" * stride
        old = edit.pack(parent, edit.BASE, source, gate)
        a = edit.pack(parent, edit.GATE, source, gate)
        b = edit.pack(parent, edit.MIX, source, gate)
        both = edit.pack(parent, edit.BOTH, source, gate)
        self.assertEqual(a[head + 4 : -stride], old[head + 4 : -stride])
        self.assertEqual(
            b[:start] + b[start + 3 * stride :], old[:start] + old[start + 3 * stride :]
        )
        self.assertEqual(both, a[:start] + source + a[start + 3 * stride :])
        self.assertEqual(a[-stride:], gate)
        self.assertEqual(len(both), len(parent))
        self.assertRaises(ValueError, edit.pack, parent, edit.MIX, b"", gate)

    def test_guard_cases_are_only_training_subjects(self):
        import dense_three_compare_guard as g

        cases = list(g.variants())
        self.assertEqual(len(cases), 192)
        self.assertEqual({i // 32 for i, q, p in cases}, set(range(12)))
        self.assertEqual(
            Counter(q["gold"] for i, q, p in cases),
            {"FACT": 96, "WEB": 48, "YES": 24, "NO": 24},
        )

    def test_decoder_checks_an_independent_output(self):
        import dense_three_compare_repeat as repeat

        x = repeat.stage()
        self.assertEqual(x.built.__defaults__, (repeat.BUILD,))
        for mode in (t.MAIN, t.TOOLS):
            self.assertIn("decision[24]<0.7f", x.program(mode))
        self.assertEqual(x.e.path(x.e.RESET), x.e.path(x.e.BASE))

    def test_no_credit_for_unnecessary_requests(self):
        import dense_three_compare_repeat_report as audit

        w = c.s.WORDS
        y = w["YES"] + [1032, 1050, 2]
        bad = [w["FACT"], [2], w["NO"], w["YES"], y]
        self.assertEqual(
            audit.error_counts([(tuple(s), "") for s in bad], [y] * 5), [1] * 5
        )
