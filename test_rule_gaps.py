from unittest import TestCase

import numpy as np

import rule_depth_trial as trial
import rule_gaps as g
import rule_gaps_fit as f


class BypassTests(TestCase):
    def test_trace(self):
        rows = [
            ("a", "fit", [1, 2, 3], [0, 1], 1),
            ("b", "check", [1, 2, 3], [0, 1], 2),
        ]
        self.assertEqual(g.payload(rows), b"2\n3 1 2 3 2 0 1\n2 1 2 0\n")
        text = (
            "FIT 2\noriginal 0 0\n"
            + "".join(f"{a}-{b} 1 0.45\n" for a, b in g.WINDOWS)
            + "RESTORED\n"
        )
        ans = g.parse(text.encode(), rows)
        self.assertEqual(ans, [[[True, 0.45]] * 37])
        g.validate({"effects": ans, "seconds": 1}, rows)
        for old, new in (
            ("FIT 2", "FIT 1"),
            ("original 0 0", "original 0 1"),
            ("6-6", "8-8"),
            ("RESTORED", ""),
            ("0.45", "nan"),
            ("0.45", "-0.2"),
        ):
            with self.assertRaises(ValueError):
                g.parse(text.replace(old, new).encode(), rows)

    def test_cost(self):
        layouts = f.candidates()
        self.assertEqual(len(layouts), 877)
        for blocks, idx in layouts.items():
            self.assertEqual(len(idx), 7)
            self.assertEqual(len(f.WIDE.intersection(blocks)), 3)
            self.assertEqual(
                tuple(
                    k for i in idx for k in range(g.WINDOWS[i][0], g.WINDOWS[i][1] + 1)
                ),
                blocks,
            )

    def test_frozen(self):
        rows = [(k, s) for k in f.base.KINDS for s in ("select", "check")]
        x = [[(False, (i + 1) ** 2) for i in range(37)] for _ in rows]
        a = f.choose(rows, x)
        for j in (1, 3, 5):
            x[j] = x[j][::-1]
        b = f.choose(rows, x)
        for k in f.LABELS:
            self.assertEqual(a[k]["blocks"], b[k]["blocks"])
            self.assertEqual(a[k]["select"], b[k]["select"])
            self.assertNotEqual(a[k]["check"], b[k]["check"])
        self.assertEqual(b["least"]["select"]["rank"], 1)
        self.assertEqual(b["most"]["select"]["rank"], 877)

    def test_rename(self):
        layout = next(iter(f.candidates()))
        names = [
            f.base.keep_name(f"blk.{i}.ffn_down.weight", layout) for i in range(26)
        ]
        self.assertEqual([i for i, x in enumerate(names) if x is None], list(layout))
        self.assertEqual(
            [x for x in names if x], [f"blk.{i}.ffn_down.weight" for i in range(16)]
        )
        for bad in (layout[::-1], layout[1:], (6,) * 10, layout[1:] + (25,)):
            with self.assertRaises(ValueError):
                f.base.keep_name("blk.6.ffn_down.weight", bad)
        for k in f.ARMS:
            for task in trial.TASKS:
                self.assertIn(f.DONE, trial.job(k, task).requires)

    def test_features(self):
        counts = [2, 1]
        flat = np.concatenate(
            [
                np.full(n * w, i**2 + offset + shift, dtype="f4")
                for n, offset in zip(counts, (0, 2000), strict=True)
                for i in range(5, 25)
                for w, shift in ((g.t.WIDTH, 0), (g.t.HIDDEN, 1000))
            ]
        )
        for a, b in ((6, 6), (6, 7), (12, 13), (24, 24)):
            x, y = f.arrays(flat, counts, (a, b))
            self.assertEqual(x.shape, (3, g.t.WIDTH))
            self.assertEqual(y.shape, (3, g.t.HIDDEN))
            np.testing.assert_array_equal(
                x[:, 0], np.array([0, 0, 2000]) + (a - 1) ** 2
            )
            self.assertTrue((y == b**2 - (a - 1) ** 2).all())
        with self.assertRaises(ValueError):
            f.arrays(flat[:-1], counts, (6, 7))

    def test_summary(self):
        import rule_gaps_report as report

        rows = [(k, s) for k in f.base.KINDS for s in ("select", "check")]
        x = [
            [(False, (j + 1) * (i + 1) ** 2) for i in range(37)]
            for j in range(len(rows))
        ]
        result = report.stability(rows, x)
        for v in result.values():
            self.assertAlmostEqual(v, 1, places=4)
        for k, j in zip(f.LABELS, (0, -1), strict=True):
            self.assertEqual(
                f.choose(rows, x)[k]["blocks"],
                list(f.ranking(f.effects(rows, x, "select"))[j][1]),
            )

    def test_fixed_slots(self):
        unpadded = trial.sources([1, 2])
        fixed = trial.sources([1, 2], fixed=True)
        self.assertEqual(unpadded[0], fixed[0])
        self.assertEqual(unpadded[2], fixed[2])
        self.assertIn("Conditional tokens disagree", fixed[2])
        self.assertIn("Rollback changed reply", fixed[2])
        self.assertIn("result[i].back()==2)) continue;", unpadded[1])
        self.assertNotIn("result[i].back()==2)) continue;", fixed[1])
        self.assertIn("if(!t || result[active[j]].back()!=2)", fixed[1])
        for k in f.ARMS:
            self.assertEqual(trial.marker(k, "short").name, f"short-{k}-fixed.json")
            self.assertEqual(trial.marker(k, "tools").name, f"tools-{k}.json")
        self.assertEqual(trial.marker("repair", "short").name, "short-repair.json")

    def test_transfer_ranks(self):
        import rule_gaps_transfer as transfer

        wide = "\n".join(transfer.sources())
        self.assertNotIn("2386197504ULL", wide)
        self.assertIn("3244981248ULL", wide)
        self.assertIn("Width=8448", wide)
        self.assertIn("Rollback failed", wide)
        self.assertIn("Self replay failed", wide)
        by_kind = {k: [(i + 1.0,) for i in range(37)] for k in f.base.KINDS}
        flipped = {k: list(reversed(v)) for k, v in by_kind.items()}
        for delta in (None, 0, 1):
            np.testing.assert_allclose(
                transfer.associations(by_kind, by_kind, delta), np.ones(4)
            )
            np.testing.assert_allclose(
                transfer.associations(by_kind, flipped, delta), -np.ones(4)
            )
        with self.assertRaises(ValueError):
            transfer.associations(by_kind, flipped, 2)
