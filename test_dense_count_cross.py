import itertools
import unittest

import dense_count_cross_report as report

trial, fit, swap = report.trial, report.fit, report.swap
h, x = trial.h, report.x


class TestPuzzles(unittest.TestCase):
    def test_unseen(self):
        cases = h.cases()
        self.assertEqual(len(cases), 960)
        self.assertEqual(len({q["user"] for q, _ in cases}), 960)
        for idx, (q, (a, b, values)) in enumerate(cases):
            letter = x.LETTERS.index(q["gold"])
            self.assertEqual(values.count(1), 1)
            self.assertEqual(values[letter], 1)
            self.assertIn(letter, (a, b))
            self.assertEqual(cases[idx ^ 2][0]["gold"], q["gold"])
            self.assertNotEqual(cases[idx ^ 1][0]["gold"], q["gold"])
            self.assertEqual(
                q["user"].splitlines()[:4], cases[idx ^ 1][0]["user"].splitlines()[:4]
            )

    def test_cross_preserves_counts(self):
        for (q, meta), (u, other) in zip(x.puzzles(), h.transfer(False), strict=True):
            self.assertEqual(meta, other)
            self.assertEqual(q["gold"], u["gold"])
            self.assertNotEqual(q["user"], u["user"])
        self.assertTrue(
            any(
                left[1] != right[1]
                for left, right in zip(x.puzzles(), h.transfer(True), strict=True)
            )
        )

    def test_transfer_gate(self):
        counts = {
            m: {k: [384, 100, 12, 3] for k in ("cross", "new")} for m in trial.ORDER
        }
        for key in counts[fit.COUNT]:
            counts[fit.COUNT][key] = [384, 105, 13, 4]
        guard = [0, 2, 61, 0, 2]
        self.assertTrue(report.wins(counts, guard))
        self.assertFalse(report.wins(counts, [1, 2, 61, 0, 2]))
        self.assertFalse(report.wins(counts, [0, 2, 61, 1, 3]))
        counts[fit.DIRECT]["new"][2] = 13
        self.assertFalse(report.wins(counts, guard))

    def test_chain(self):
        for a in h.PARENTS:
            jobs = list(trial.jobs(a))
            self.assertEqual(len(jobs), len(trial.ORDER))
            for before, after in itertools.pairwise(jobs):
                self.assertIn(before.marker, after.requires)
            self.assertIn(jobs[-1].marker, list(swap.jobs(a))[-1].requires)
            self.assertTrue(all("memory_watch.py" in v.command for v in jobs))


class TestEdit(unittest.TestCase):
    def test_ridge(self):
        import numpy as np

        x = np.eye(24)
        y = np.arange(24).reshape(-1, 3)
        with self.assertRaises(ValueError):
            fit.ridge(x, y)
        learned = fit.ridge(x[:8], y)
        self.assertEqual(learned.shape, (3, 24))
        self.assertLess(np.abs(x[:8] @ learned.T - y).max(), 0.7)
        with self.assertRaises(ValueError):
            fit.ridge(x * 0, x)

    def test_both_adapter_axes(self):
        import numpy as np

        rng = np.random.default_rng(997)
        for name in (fit.UP, fit.GATE, fit.DOWN):
            for rank in (0, 4, 8):
                old = {}
                if rank:
                    old[name + ".lora_a"] = rng.normal(0, 0.01, (rank, 21)).astype("f2")
                    old[name + ".lora_b"] = rng.normal(0, 0.01, (17, rank)).astype("f2")
                base = {name: rng.normal(0, 0.01, (17, 21)).astype("f")}
                slots = [1, 5, 9]
                shape = (17, 3) if name == fit.DOWN else (3, 21)
                desired = rng.normal(0, 0.02, shape)
                fresh = fit.edit(name, base[name], old, slots, desired)
                drift = fit.verify_delta(base, old, fresh, name, slots, desired)
                self.assertLess(drift, 0.0001)
                self.assertEqual(fresh[name + ".lora_a"].dtype, "<f2")

    def test_quadratic_sign(self):
        import numpy as np

        u = np.arange(-2, 3.0)
        approx = (fit.silu(6 + u) - fit.silu(6 - u)) * u / 2
        self.assertEqual(approx.argmin(), 2)
        self.assertTrue(np.allclose(approx, u * u, atol=0.08))
        suppressed = (fit.silu(-10 + u) - fit.silu(-10 - u)) * u / 2
        self.assertLess(abs(suppressed).max(), 0.004)

    def test_slot_separation(self):
        import numpy as np

        z = np.zeros((4, fit.HIDDEN))
        picks = fit.select(z, np.ones((3, fit.HIDDEN)))
        self.assertEqual(len({k // 256 for k in picks}), fit.N)

    def test_label_screen(self):
        import numpy as np

        truth, y = fit.labels()
        z = np.hstack([truth, y])
        for k in ("permutation", "order"):
            self.assertEqual(fit.probe(z)[k], [[384, 192, 48], [384, 192, 48]])


class TestSwap(unittest.TestCase):
    def rows(self):
        cases = h.cases()
        native = []
        for q, _ in cases[: swap.N]:
            i = x.LETTERS.index(q["gold"])
            z = [0.0] * 8 + [x.CODES[i], 2.0]
            z[i] = 2.0
            native.append(z)
        rows = [list(native[j if k < 0 else k]) for j, k in swap.design()]
        return cases, native, rows

    def test_symmetric_transfer(self):
        cases, native, rows = self.rows()
        for name, counts in swap.summary(rows, native, cases).items():
            self.assertIn(name, ("cross", "new"))
            self.assertEqual(counts, [0, [384, 384, 384, 384], [384, 384, 0, 384]])
        self.assertEqual(report.score(native[:384], cases[:384]), [384, 384, 192, 48])
        self.assertEqual(
            report.score(native[384:], cases[384:768]), [384, 384, 192, 48]
        )

    def test_bad_restoration(self):
        _, _, rows = self.rows()
        rows[-1][0] += 1.0
        with self.assertRaises(ValueError):
            swap.validate(rows)

    def test_hook(self):
        source = swap.source()
        self.assertIn("ffn_swiglu-25", source)
        self.assertIn("state.hits==1", source)
        self.assertIn("tap.donor>=0", source)
        self.assertNotIn("state.last.data()", source)
        self.assertEqual(len(list(swap.design())), 2336)


class TestOverlaps(unittest.TestCase):
    def test_lost_triple(self):
        import dense_context_report as original

        cases = x.cases()
        tokens = dict(zip(x.LETTERS, x.CODES, strict=True)) | x.gain.tab.ACTIONS

        def fake(tok):
            z = [0.0] * 8 + [x.CODES[0], 0.0]
            z[x.TARGETS.index(tok)] = 1.0
            if tok not in x.TARGETS[4:6]:
                z[-2:] = [tok, 1.0]
            return z

        rows = [fake(tokens[q["gold"]]) for q, _ in cases]
        changed = rows.copy()
        changed[0] = fake(x.gain.FACT)
        changed[x.LOGIC] = fake(x.gain.FACT)
        self.assertEqual(
            original.differences(cases, rows, changed),
            [383, 0, 1, 575, 0, 1, 191, 0, 1],
        )
