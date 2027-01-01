import unittest
from collections import Counter
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import dense_three_prompt_report as report

p = report.plan
stats, scan = p.stats, p.stats.scan


class Reading(unittest.TestCase):
    def test_chunked_equals_full(self):
        g = np.random.default_rng(2048)
        x = g.normal(size=(17, 12)).astype("f")
        d = g.normal(size=(21, 12)).astype("f")
        ref = np.stack([x[:, i : i + 3] @ d[:, i : i + 3].T for i in range(0, 12, 3)])
        self.assertTrue(
            np.allclose(
                stats.gram(x, d, 3, 6), stats.rank.screen.gram(ref), atol=1.0e-6
            )
        )
        with self.assertRaises(ValueError):
            stats.gram(x, d, 5)
        with self.assertRaises(ValueError):
            stats.gram(x * 0, d, 3)

    def test_capture(self):
        code = scan.program()
        self.assertIn("i+1<positions", code)
        self.assertIn("head.collect(t,n)", code)
        self.assertIn("Prompt was split", code)
        self.assertIn("repeats[j-288]", code)
        self.assertEqual(scan.STRIDE, 4 * (33 * sum(scan.states.WIDTHS) + 1))

    def test_last_token(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(scan.states, "N", 2),
            patch.object(scan.states, "REPEATS", [0]),
            patch.object(scan.states, "STRIDE", 2),
            patch.object(scan, "STRIDE", 5),
        ):
            a, b = (p.Path(tmp) / k for k in ("old", "new"))
            a.write_bytes(b"123412")
            b.write_bytes(b"12XXX34XXX12XXX")
            scan.same(a, b)
            b.write_bytes(b"12XXX34XXX11XXX")
            with self.assertRaises(ValueError):
                scan.same(a, b)

    def test_history_changes_selection(self):
        g = np.array(
            [np.diag([1, 2, 6, 7])] * 3 + [np.diag([6, 1, 2, 7])] * 4, dtype=float
        )
        groups = [g, g, g, g]
        ref = [[1, 0], [2, 0], [2, 1]]
        chosen = p.choose(groups, ref, True)
        self.assertIn([1, 1], chosen)
        self.assertNotIn([1, 0], chosen)
        self.assertEqual(Counter(i for i, _ in chosen), Counter(i for i, _ in ref))
        with self.assertRaises(ValueError):
            p.choose(groups, ref, True, (2,))
        with self.assertRaises(ValueError):
            p.choose(groups, [[0, 0]], True)

    def test_peak_and_budget(self):
        groups = [np.array([np.eye(6)] * 7) for i in range(5)]
        groups[0] *= 0.001
        groups[1] *= 1.5
        groups[2] *= 1.5
        ref = [[1, 0], [1, 1], [2, 2], [2, 3]]
        chosen = p.choose(groups, ref, False)
        self.assertEqual({i for i, k in chosen}, {1, 2, 3, 4})
        self.assertEqual(len(set(map(tuple, chosen))), 4)
        self.assertEqual(sum(i in p.old.ADAPTED for i, k in chosen), 2)

    def test_cancellation(self):
        g = np.eye(6)
        g[0, 1] = g[1, 0] = -0.98
        g[1, 1] = 1.1
        groups = [np.stack([g] * 7) for _ in range(2)]
        chosen = p.choose(groups, [[1, 0], [1, 2]], True)
        self.assertEqual(chosen, [[1, 0], [1, 1]])
        self.assertAlmostEqual(p.errors(groups, chosen)[-1], np.sqrt(0.14))
        self.assertAlmostEqual(p.errors(groups, chosen)[0], np.sqrt(0.07))

    def test_repeat_uses_same_shuffle(self):
        ref = [[i, j] for i, size in enumerate(p.rank.SIZES) for j in range(size // 2)]
        x = [np.stack([np.eye(size)] * 3) for size in p.rank.SIZES]
        baseline = p.rank.path(x, p.rank.CONTROL, 53)
        self.assertEqual(p.randomize(ref[:53], p.rank.SIZES), list(map(list, baseline)))

    def test_layers(self):
        g = [np.stack([np.eye(size) / size] * 7) for size in p.rank.SIZES]
        doc = {
            "train": [z.tolist() for z in g],
            "hold": [z.tolist() for z in g],
            "raw": "a" * 64,
        }
        stats.validate(doc)
        doc["train"][1][1][2][3] = 2
        with self.assertRaises(ValueError):
            stats.validate(doc)

    def test_replication(self):
        self.assertEqual(
            report.subset({("test", 4), ("test", 5), ("test", 7)}),
            {("test", 5), ("test", 7)},
        )
        for panel in report.trial.PANELS:
            jobs = list(report.trial.jobs(panel))
            self.assertEqual(
                [k.marker for k in jobs],
                [report.trial.marker(panel, a) for a in report.fit.ORDER],
            )
            self.assertEqual(
                jobs[-1].command[-3:],
                (report.trial.SCRIPT.name, panel, report.fit.RESET),
            )
            self.assertIn(jobs[0].marker, jobs[-1].requires)


class LongBudget(unittest.TestCase):
    def test_equal_short_retention_can_hide_losses(self):
        compare = report.existing.previous.earlier.transitions
        self.assertEqual(
            compare({1, 2, 3}, {1, 3, 4, 5}, {1, 3, 4}, {1, 2, 3, 4, 5, 6}),
            (6, 4, 2, 2, 1, 1, 1),
        )
        self.assertEqual(compare({1, 2}, {1, 3}, {1, 2}, {1}), (1, 1, 0, 0, 0, 0, 0))
