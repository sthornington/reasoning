import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_digit_head_report as r

d, app, pick, tap = r.data, r.experiment, r.pick, r.tap


class Attention(unittest.TestCase):
    def test_panel(self):
        qs = list(d.fresh())
        self.assertEqual(len(qs), 128)
        self.assertEqual(len({q["user"] for q in qs}), 128)
        for j, q in enumerate(qs):
            self.assertEqual(q["gold"], qs[j ^ 2]["gold"])
            self.assertEqual(q["gold"], qs[j ^ 1]["gold"])
            self.assertNotEqual(q["value"], qs[j ^ 1]["value"])
            self.assertEqual(q["value"], qs[j ^ 2]["value"])
            self.assertEqual(q["value"], qs[j ^ 4]["value"])
        ids = list(d.blocks())
        for i in range(16):
            part = ids[12 * i : 12 * i + 12]
            self.assertEqual(
                [x[1] for x in part], ["same"] * 8 + ["conflict"] * 2 + ["equal"] * 2
            )
            self.assertEqual({g[0] for g in part}, {i})
        self.assertEqual(d.positions([1048, 1046, 1054] * 3), [2, 5, 8])

    def test_equal_is_a_real_margin(self):
        self.assertEqual(r.measure([1053, *range(10)], [44, 45, 45], 1), (1, 0, 2, 1))
        self.assertEqual(r.measure([1053, *range(10)], [44, 45, 43], 2), (0, 0, -2, -1))
        with self.assertRaises(ValueError):
            r.measure([1053, *range(10)], [44, 44, 45], 1)

    def test_station_validation(self):
        a = [(1, 0, 2.0, 5.0)] * d.N
        b = [(0, 1, -2.0, 0.0)] * d.N
        held = [24 * i + j for i in range(8, 16) for j in range(16)]
        self.assertEqual(r.robustness(a, held), [64, 64, 64, 8])
        self.assertTrue(r.decision(a, b, b, held))
        self.assertFalse(r.decision(a, b, a, held))
        self.assertFalse(r.decision(a, a, b, held))
        for i in range(8, 16):
            b[24 * i] = (0, 0, 200.0, 0.0)
        self.assertFalse(r.decision(a, b, b, held))

    def test_site_order(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Offline image required")
        q = np.zeros((4, tap.L, tap.Q))
        keys = np.zeros((4, tap.L, 3, tap.K))
        for l, h, strength in [(4, 9, 14), (4, 8, 13), (7, 17, 12)]:
            keys[:, l, 1, (h // 4) * 128] = 1
            keys[:, l, 2, (h // 4) * 128] = -1
            q[:, l, h * 128] = np.array([1, 1, -1, -1]) * strength
        sites = pick.rank(q, q * 0, keys, [1, 1, 2, 2])
        self.assertEqual([s[:2] for s in sites], [[4, 9], [7, 17]])
        with self.assertRaises(ValueError):
            pick.rank(q, q * 0, keys, [1] * 4)

    def test_specific_head_and_wrong_month(self):
        with TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "test", Path(tmp) / "patch"
            layer, head = 3, 17
            n = 4
            with src.open("wb") as s:
                for i in range(n):
                    for j, offset in enumerate((0, tap.Q + 3 * tap.K)):
                        s.seek(
                            ((i * tap.L + layer) * tap.WIDTH + offset + head * tap.D)
                            * 4
                        )
                        s.write(bytes([i + j * 10]) * tap.D * 4)
            app.write(src, dst, layer, head, n)
            self.assertEqual(
                list(dst.read_bytes()[:: tap.D * 4]),
                [a for i in range(4) for a in (i, i ^ 2, i + 10, (i ^ 2) + 10)],
            )
            with self.assertRaises(ValueError):
                app.write(src, dst, layer, 32, n)


class Native(unittest.TestCase):
    def test_perturbations_and_adjacent_control(self):
        import dense_native_source as n

        original = [1.0] * tap.D
        other = [0.25] * tap.D
        out = [-2.0] * tap.D
        self.assertEqual(
            n.perturb(original, other, out),
            [other, [1.75] * tap.D, [0.0] * tap.D, [-4.0] * tap.D],
        )
        self.assertEqual(original, [1.0] * tap.D)
        with self.assertRaises(ValueError):
            n.perturb(original[:-1], other, out)
        refs = list(n.jobs())
        self.assertEqual(len({w.marker for w in refs}), 2)
        self.assertTrue(all(n.exp.marker(0) in w.requires for w in refs))

    def test_ablation_and_amplification_both_required(self):
        import dense_native_source as n

        ids = [i * 24 + j for i in range(8) for j in range(16)]
        current = {
            "unchanged": [(i % 2, 0, 0.0, 0.0) for i in range(d.N)],
            "zero": [(1, 0, 0.0, 1.0)] * d.N,
            "double": [(0, 0, 0.0, -1.0)] * d.N,
        }
        ref = {"zero": current["unchanged"]}
        self.assertTrue(n.decision(current, ref, ids))
        self.assertFalse(n.decision(current, current, ids))
        current["double"] = current["unchanged"]
        self.assertFalse(n.decision(current, ref, ids))
