import struct
from unittest import TestCase

import numpy as np

import dense_three_calendar_report as r

cap, f, z, swap = r.cap, r.fit, r.z, r.swap
panel, runner = cap.panel, cap.runner


class MonthTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.names = [[f"N{i}W{j}" for j in range(3)] for i in range(36)]
        cls.held = panel.examples(cls.names, True)

    def test_names_and_month_pairs(self):
        fit = panel.examples(self.names, False)
        self.assertEqual((len(fit), len(self.held)), (768, 384))

        def names(qs):
            return {q["user"].splitlines()[1] for q in qs}

        self.assertFalse(names(fit) & names(self.held))
        for i, q in enumerate(self.held):
            s = q["user"].splitlines()
            mate = self.held[i ^ 1]["user"].splitlines()
            self.assertEqual(s[-3:], mate[-3:])
            self.assertEqual(sum(a != b for a, b in zip(s[2], mate[2], strict=True)), 1)
            if q["echo"]:
                self.assertEqual(s[:3] + s[4:], self.held[i ^ 16]["user"].splitlines())
            self.assertEqual(s[-3], self.held[i ^ 4]["user"].splitlines()[-2])
            self.assertEqual(q["gold"], self.held[i ^ 4]["gold"])

    def test_reject_false_pairs(self):
        for k, v in (
            ("above", 1),
            ("user", self.held[0]["user"].replace("Event", "Changed")),
            ("gold", self.held[1]["gold"]),
        ):
            bad = [dict(self.held[0], **{k: v}), *self.held[1:]]
            self.assertRaises(ValueError, panel.validate, bad, True)

    def test_offsets(self):
        def ids(s):
            return [
                1045 if c == "-" else 1046 if c == "." else 1048 + int(c) for c in s
            ]

        for q in self.held[:32]:
            s = q["user"].splitlines()
            date = ids(s[2].split("Sample month ")[1][:7])
            seq = ids(f"{q['cutoff'] / 10:.1f}") + [3] + date + [3]
            if q["echo"]:
                seq += date + [3]
            locations = []
            for line in s[-3:-1]:
                seq += ids(line.split()[1][:-1]) + [3]
                locations.append(len(seq))
                seq += ids(line.split("magnitude ")[1][:3]) + [3]
            i = q["order"] ^ q["above"]
            self.assertEqual(
                cap.targets(seq, q), (4, 0, locations[i], locations[i ^ 1])
            )
            seq[4] = 20
            self.assertRaises(ValueError, cap.targets, seq, q)

    def test_binary_boundaries(self):
        raw = bytearray(f.SIZE)
        struct.pack_into("<i", raw, f.POLICY, 45)
        w = (1, 2, 3, 4)
        for a, weights in zip(
            f.EDITS, (w, w, (1, 2, 0, 0), (0, 0, 3, 4), (-1, -2, -3, -4)), strict=True
        ):
            expected = raw.copy()
            struct.pack_into("<i", expected, f.POLICY, 47 if a == f.SHIFT else 46)
            struct.pack_into("<4f", expected, f.OFFSET, *weights)
            self.assertEqual(f.install(raw, a, w), expected)
            self.assertRaises(ValueError, f.install, expected, a, w)
        self.assertRaises(ValueError, f.install, raw, f.LINK, [1, 2, np.nan, 4])
        raw[f.OFFSET] = 1
        self.assertRaises(ValueError, f.install, raw, f.LINK, w)
        self.assertEqual(f.head(f.C, f.BASE), f.head(f.C, f.RESET))

    @staticmethod
    def row(n=6, slot=2, gate=1.0, match=1.0, idx=0):
        raw = b"".join(
            cap.FIELD.pack(
                -1 if j == 0 else -2,
                match if j == 3 else 0,
                0,
                0,
                0,
                float(j == 1),
                0,
                0,
                0,
                j,
                0,
            )
            for j in range(n)
        )
        return (n, 0, 0, idx, 0, slot, 1, gate), (), raw

    def test_selection_and_padding(self):
        rows = [self.row(), self.row(3)]
        x = f.matrices(rows)
        w = (2, 0, 0, 0)
        for a, indices in (
            (f.BASE, [0, 0]),
            (f.LINK, [3, 0]),
            (f.LATE, [0, 0]),
            (f.SHIFT, [1, 1]),
            (f.ANTI, [0, 0]),
        ):
            np.testing.assert_array_equal(f.selection(x, a, w), indices)
        self.assertTrue(np.isneginf(x["score"][1, 3:]).all())
        for row in (self.row(match=-1), self.row(match=np.nan), self.row(idx=1)):
            self.assertRaises(ValueError, f.matrices, [row])

    def test_decision_gate(self):
        rows = [
            self.row(),
            self.row(slot=1),
            self.row(gate=0.69),
            self.row(),
            self.row(),
        ]
        self.assertEqual(
            f.predictions(rows, f.matrices(rows), [3, 3, 3, 4, 0]),
            [57445, 0, 0, 0, 14089],
        )

    def test_swap_layout(self):
        self.assertEqual(swap.layout(4), [0, 1, 1, 0, 2, 3, 3, 2])
        self.assertEqual(swap.unpair(list(range(8))), ([0, 2, 4, 6], [3, 1, 7, 5]))
        self.assertRaises(ValueError, swap.layout, 3)
        self.assertRaises(ValueError, swap.unpair, [1, 2, 3])

    def test_exact_donor_includes_truncated_values(self):
        qs = [{"gold": "YES 1 3.7"}, {"gold": "NO 1 4.0"}]
        original = [([3, 2], "YES 1 3"), ([4, 2], "NO 1 4")]
        arms = {"a": (original[::-1], 0, 0), "b": (original, 0, 0)}
        check = r.audit(qs, original, arms)
        self.assertEqual(check["nonzero decimals omitted"], 1)
        self.assertEqual(check["exact donor replies"], {"a": 2, "b": 0})
        self.assertRaises(ValueError, r.audit, qs[:1], original, arms)

    def test_reproduction(self):
        baseline = [([57445, 2], "YES")]
        blocks = {a: (baseline * 2, 0, 0) for a in f.ORDER}
        expected = {a: [57445, 57445] for a in f.ORDER[:-1]}
        self.assertEqual(z.verify(baseline, blocks, expected, 1)[f.LINK], 2)
        self.assertRaises(ValueError, z.verify, [], blocks, expected, 1)
        expected[f.LINK][0] = 14089
        self.assertRaises(ValueError, z.verify, baseline, blocks, expected, 1)

    def test_generated_programs(self):
        for kind in (runner.LOGIC, runner.TOOLS):
            src = runner.program(kind)
            self.assertEqual(src.count("relations=timeline("), 1)
            self.assertNotIn("donor[b]", src)
        self.assertIn("bridge.timeline(bridge.selected)", cap.program(runner.TOOLS))
        self.assertIn("sequence<768 && sequence%2==1", swap.program(runner.TOOLS))
        self.assertRaises(ValueError, swap.program, runner.LOGIC)

    def test_graph(self):
        jobs = [
            *runner.jobs(),
            *cap.jobs(),
            f.job(),
            z.job(),
            *swap.jobs(),
            *panel.jobs(),
            *r.transfer.jobs(r.transfer.TOOLS),
            *r.transfer.jobs(r.transfer.LOGIC),
        ]
        self.assertEqual(len({j.key for j in jobs}), 16)
        self.assertEqual(len({j.marker for j in jobs}), 16)
        self.assertIn(cap.READY, f.job().requires)
        self.assertIn(f.READY, z.job().requires)
        self.assertIn(z.READY, list(swap.jobs())[-1].requires)
        for p in r.transfer.PANELS:
            for j in r.transfer.jobs(p):
                self.assertIn(z.READY, j.requires)
