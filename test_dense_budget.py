"""Replay checks and independent optima on small instances of the allocation."""

import io
import itertools
import math
import struct
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import dense_budget_broad as broad

trial, pack = broad.a, broad.pack
a = pack.alloc


class Replay(unittest.TestCase):
    def test_replays(self):
        raw = b"0123456789abcdef012389ab"
        dst = io.BytesIO()
        a.g.tr.split(io.BytesIO(raw), dst, 4, 2, 4, 3)
        self.assertEqual(dst.getvalue(), b"01245689acde")
        for damaged in [raw[:-1], raw + b"x", raw[:-1] + b"x", raw[:10]]:
            with self.assertRaises(ValueError):
                a.g.tr.split(io.BytesIO(damaged), io.BytesIO(), 4, 2, 4, 3)

    def test_hardware_costs(self):
        for n, parameters in ((16, 2202631168), (23, 2632137728)):
            keeps = [list(range(n)) for _ in range(26)]
            shape = a.shape(keeps, n)
            self.assertEqual(shape["parameters"], parameters)
            self.assertEqual(sum(shape["widths"]), 26 * 256 * n)
            i, j = (part[0] for part in a.PARTS)
            keeps[i].append(n)
            keeps[j].pop()
            with self.assertRaises(ValueError):
                a.shape(keeps, n)
        self.assertEqual(
            a.shape([list(range(23)) for _ in range(26)], 23)["payload"],
            a.p.shape([])["payload"],
        )
        with self.assertRaises(ValueError):
            a.shape([list(range(15)) + [32] for _ in range(26)], 16)

    def test_queue(self):
        work = [
            a.g.tr.job(),
            a.g.job(),
            a.job(),
            pack.job(),
            *trial.jobs(trial.t.BOUND),
            *trial.jobs(trial.t.TRANSFER),
            *broad.jobs(),
        ]
        self.assertEqual(len(work), 30)
        later = {w.marker for w in work}
        self.assertEqual(len(later), len(work))
        for item in work:
            self.assertTrue(later.isdisjoint(item.requires))
            later.remove(item.marker)
            if item.key.endswith("-restore"):
                self.assertGreaterEqual(len(item.requires), 8)
        self.assertEqual(pack.paths(pack.WIDE), pack.paths(pack.RESTORE))
        with self.assertRaises(ValueError):
            pack.paths("even-10")

    def test_dp_optimal_both_budgets(self):
        parts = ((0, 1, 2), (3, 4))
        for seed in (13, 20, 44):
            profiles = [
                {
                    n: (((j + seed) * n) % 13 + 4, ((j + seed) * n**2) % 4 + 1, [])
                    for n in (1, 2, 3)
                }
                for j in range(5)
            ]

            def objective(counts, profiles=profiles):
                chosen = [row[n] for row, n in zip(profiles, counts, strict=True)]
                return max(x[0] for x in chosen), sum(x[1] for x in chosen)

            choices = [
                c
                for c in itertools.product((1, 2, 3), repeat=5)
                if sum(c[:3]) == 6 and sum(c[3:]) == 4
            ]
            peak = a.assignment(profiles, parts, 2, a.PEAK)
            total = a.assignment(profiles, parts, 2, a.MEAN)
            self.assertEqual(objective(peak), min(map(objective, choices)))
            self.assertEqual(objective(total)[1], min(objective(c)[1] for c in choices))
            with self.assertRaises(ValueError):
                a.solve(profiles, parts[0], 10)
            with self.assertRaises(ValueError):
                a.solve(profiles, parts[1], 4, 0)

    def test_signed_interaction(self):
        # Removing index 1 jointly with 3 cancels their otherwise large writes.
        x = [0.25, -1, 0.5, 1]
        y = [0.01, -0.8, 0.1, 1]
        mats = [[[i * j for j in v] for i in v] for v in [x, y]]
        options = a.sweep(mats, 1)
        self.assertEqual(options[2][2], [0, 2])
        for n, (peak, mean, keep) in options.items():
            deleted = sorted(set(range(4)) - set(keep))
            actual = [sum(v[i] for i in deleted) ** 2 for v in (x, y)]
            self.assertTrue(math.isclose(max(actual), peak, abs_tol=1e-8))
            self.assertTrue(math.isclose(sum(actual) / 2, mean, abs_tol=1e-8))
            self.assertEqual(len(keep), n)

    @unittest.skipUnless(find_spec("numpy"), "Study image supplies NumPy")
    def test_output_and_earlier_metric(self):
        import numpy as np

        rng = np.random.default_rng(45)
        last = rng.normal(size=(768, 33 * 4)).astype("f")
        early = rng.normal(size=(768, 5, 33 * 4)).astype("f")
        down = rng.normal(size=(33, 4, 18)).astype("f")
        with patch.multiple(a.g.m, BLOCK=4, FULL=132, HIDDEN=18):
            metrics = a.g.matrices(down, last, early, False)
            check = a.g.matrices(down, last, None, True)
            self.assertEqual(metrics.shape, (9, 33, 33))
            self.assertEqual(check.shape, (8, 33, 33))
            last[512:] *= -77
            early[512:] += 1e3
            np.testing.assert_array_equal(
                metrics, a.g.matrices(down, last, early, False)
            )
        x = early[:512].reshape(-1, 132)
        w = down.reshape(132, 18)
        loss = np.linalg.norm(x[:, :12] @ w[:12]) ** 2 / np.linalg.norm(x @ w) ** 2
        self.assertAlmostEqual(float(loss), float(metrics[-1, :3, :3].sum()), places=5)


class Opening(unittest.TestCase):
    def test_both_verdict_continuations(self):
        import dense_budget_force as f

        question = {"gold": "NO", "card": "103", "value": 25}
        natural = ["WEB 2022-05", 7, True]
        branches = [
            [19, natural],
            [f.YES, ["YES 103 2.4", 10, True]],
            [f.NO, ["NO 103 2.5", 10, True]],
        ]
        records = {
            mode: {order: [[[19, 1.0, 3.0, pick], answer]] for order in f.e.ORDERS}
            for mode, (pick, answer) in zip(f.MODES, branches, strict=True)
        }
        stats = f.assess([question], [natural], records)
        self.assertEqual(stats["oracle"], {0})
        self.assertFalse(stats["binary"])
        self.assertFalse(stats["both"])
        self.assertEqual(stats["costs"], [3.0])
        records[f.BEST][f.e.ORDERS[1]][0][0][-1] = f.NO
        with self.assertRaises(ValueError):
            f.assess([question], [natural], records)
        records[f.BEST][f.e.ORDERS[0]][0][0][-1] = f.NO
        with self.assertRaises(ValueError):
            f.assess([question], [natural], records)

    def test_source_and_prerequisites(self):
        import dense_budget_force as f

        self.assertEqual(f.source().count("runner.generate(number(),cmd)"), 1)
        jobs = list(f.jobs())
        self.assertEqual(len(jobs), 1 + len(trial.ORDER))
        for k, item in zip(trial.ORDER, jobs[1:], strict=True):
            self.assertIn(f.BUILD, item.requires)
            self.assertIn(trial.marker(k, trial.t.BOUND), item.requires)
            self.assertEqual(item.marker, f.marker(k))


class IndependentCheck(unittest.TestCase):
    def test_pairs(self):
        import dense_budget_cases as d

        samples = list(d.pairs())
        self.assertEqual(len(samples), 288)
        self.assertEqual(len({q[0] for *_, pair in samples for q in pair}), 576)
        for seed, level, kind in itertools.product(d.SEEDS, d.LEVELS, d.lesson.KINDS):
            self.assertEqual(sum(r[:3] == (seed, level, kind) for r in samples), 12)
        with patch.object(d, "SEEDS", d.SEEDS[:1] * 3), self.assertRaises(ValueError):
            list(d.pairs())

    def test_gate_change_and_replay(self):
        import dense_budget_intervene as native

        original = struct.pack("33f", *range(1, 34))
        masked = bytes(4) + original[4:]
        row = masked + struct.pack("<i", 52)

        def run(raw):
            dst = io.BytesIO()
            top = native.split(io.BytesIO(raw), dst, [0], io.BytesIO(original * 48))
            return dst.getvalue(), top

        with (
            patch.object(native.d, "N", 48),
            patch.multiple(native, COUNT=1, BLOCK=4, STRIDE=132),
        ):
            raw = row * 49
            self.assertEqual(run(raw), (masked * 48, [52] * 48))
            for invalid in [
                original[:4] + raw[4:],
                bytes(8) + raw[8:],
                raw[:-1] + b"x",
                raw + b"x",
                raw[:-1],
            ]:
                with self.assertRaises(ValueError):
                    run(invalid)

    @unittest.skipUnless(find_spec("numpy"), "Study image supplies NumPy")
    def test_signed_error_by_pair(self):
        import numpy as np

        from dense_budget_outlier import breakdown

        x = np.ones((4, 3))
        out = breakdown(x, x * 0.1, x * 0.2)
        for key, value in {
            "before": 0.01,
            "after": 0.09,
            "self": 0.04,
            "cross": 0.04,
            "harmed": 4,
            "largest_share": 0.25,
            "effective": 4,
            "leave_min": 0.08,
            "leave_max": 0.08,
        }.items():
            self.assertAlmostEqual(out[key], value)
        cancelled = breakdown(x, x * 0.1, -x * 0.1)
        self.assertIsNone(cancelled["largest_share"])
        self.assertLess(cancelled["cross"], 0)
        with self.assertRaises(ValueError):
            breakdown(x * 0, x, x)


class Expansion(unittest.TestCase):
    def test_provenance_and_constant_control(self):
        import dense_probe_expand as x

        qs = list(x.p.tasks(x.COUNT))
        self.assertEqual(len(qs), 128)
        self.assertEqual(qs[:32], list(x.p.tasks()))
        gold = [[label, 4, True] for _, _, label in qs]
        stats, table = x.targets(qs, gold)
        self.assertEqual(stats["qualified"], 32)
        self.assertEqual(
            x.duplicate_map(table),
            {
                x.DIRECT: x.DIRECT,
                x.VERIFIED: x.VERIFIED,
                x.EXACT: x.VERIFIED,
                x.BLIND: x.VERIFIED,
                x.OPPOSITE: x.OPPOSITE,
            },
        )
        zero = [["A" if k[2] == "open" else "0000", 4, True] for k, _, _ in qs]
        stats, fake = x.targets(qs, zero)
        self.assertEqual(stats["qualified"], 0)
        self.assertEqual(stats["ranked"], 32)
        self.assertTrue(all(len(set(v)) == 1 for v in fake[x.BLIND]))
        self.assertNotEqual(fake[x.VERIFIED], fake[x.BLIND])

    def test_partial_resumption(self):
        import dense_probe_expand as x

        batch = [["", x.CAP, False]] * x.BATCH
        x.validate({"rows": batch, "seconds": 1}, 96)
        for rows in [
            batch[:-1],
            batch * 5,
            [["A", x.CAP, False]] * x.BATCH,
            [["", 3, False]] * x.BATCH,
        ]:
            with self.assertRaises(ValueError):
                x.validate({"rows": rows, "seconds": 1}, 96)
