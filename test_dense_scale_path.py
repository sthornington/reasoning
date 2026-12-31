"""Test common history construction, local controls and independent replay isolation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import dense_scale_entry_trial as base
import dense_scale_path_trial as trial

d, tr = trial.d, trial.d.tr


class TestPath(TestCase):
    def test_common_history_and_early_stop(self):
        pairs = [([a] * 6, [a + 1] * 6) for a in (42, 44, 46)]
        seq, k = tr.requests(pairs, [(50, 51, 35, 99), (2, 98), (70,) * 8])
        self.assertEqual(k, [2, 0, 8])
        self.assertEqual(len(seq), 18)
        for i in range(0, len(seq), 2):
            self.assertEqual(seq[i][6:], seq[i + 1][6:])
            self.assertFalse({2, 35, 98, 99} & set(seq[i]))
        self.assertRaises(ValueError, tr.requests, pairs, [(2,)])
        self.assertRaises(ValueError, tr.terms, [0] * tr.e.N)
        self.assertRaises(ValueError, tr.terms, [9] * tr.e.N)
        rows = tr.terms([8] * tr.e.N)
        self.assertEqual(len(rows), 1440)
        self.assertTrue(
            all(
                rows[i][:2] == rows[i ^ 1][:2] and rows[i][2] == i % 2
                for i in range(len(rows))
            )
        )

    def test_strip_drops_all_predictions_and_checks_repeats(self):
        m = tr.x.FIT
        width = tr.x.width(m)
        size = 4 * (width + tr.x.f.W)
        a = [
            b"x" * (12 * width) + bytes([i]) * size + b"Z" * tr.c.trace.REC.size
            for i in range(4)
        ]
        with TemporaryDirectory() as tmp:
            raw, dest = Path(tmp) / "in", Path(tmp) / "out"
            raw.write_bytes(b"".join(a + [a[i] for i in tr.DUP]))
            tr.strip(m, raw, 4, dest)
            self.assertEqual(
                dest.read_bytes(), b"".join(bytes([i]) * size for i in range(4))
            )
            raw.write_bytes(raw.read_bytes()[:-1] + b"0")
            self.assertRaises(ValueError, tr.strip, m, raw, 4, dest)

    def test_fit(self):
        import numpy as np

        rng = np.random.default_rng(663)
        raw = rng.normal(size=(32, 80))
        guard = rng.normal(size=(11, 80))
        reader = rng.normal(size=80) / 5
        write = rng.normal(size=12)
        start = rng.normal(size=(32, 12))
        end = start + np.outer(raw @ reader, write) + rng.normal(size=(32, 12))
        depths = np.repeat([1, 2, 4, 8], 8)
        basis, ps = d.solve(raw, start, end, depths, guard, reader, write, rank=13)
        self.assertTrue(np.array_equal(basis[0], write))
        self.assertEqual(set(ps), set(d.ARMS))
        self.assertFalse(ps[d.NULL].any())
        for name, proj in ps.items():
            if name != d.NULL:
                self.assertTrue(np.array_equal(proj[:, 0], reader))
            self.assertLess(np.max(np.abs(guard @ proj[:, 1:])), 1e-8)
        self.assertFalse(ps[d.OPEN][:, 1:].any())
        predicted = {m: (raw @ p) @ basis for m, p in ps.items()}
        matched = d.error(end - start, predicted[d.MATCH])
        self.assertLess(matched[1], 0.02)
        self.assertLess(matched[2], 0.02)
        self.assertGreater(d.error(end - start, predicted[d.SWAP])[2], 1)
        self.assertLess(
            d.error(end[np.arange(32) ^ 1] - start, predicted[d.SWAP])[1], 0.02
        )
        self.assertEqual(d.error(end - start, predicted[d.NULL]), [32, 1, 1])
        depths[3] = 8
        self.assertRaises(
            ValueError, d.solve, raw, start, end, depths, guard, reader, write, 13
        )

    def test_jobs_isolated(self):
        jobs = [tr.job(), d.job()]
        for suite in (trial.TAG, trial.CHECK, trial.t.LONG, trial.TOOLS):
            jobs.extend(trial.jobs(suite))
        self.assertEqual(len(jobs), 21)
        self.assertEqual(len({q.key for q in jobs}), len(jobs))
        self.assertEqual(len({q.marker for q in jobs}), len(jobs))
        self.assertIn(tr.READY, jobs[1].requires)
        for j in jobs[2:]:
            self.assertIn(d.READY, j.requires)
            self.assertIn(trial.SCRIPT.name, j.command)
            self.assertTrue(j.marker.is_relative_to(d.ROOT))
        self.assertIsNot(base.controller.d, d)
        self.assertIs(trial.controller.controller.d, d)
        self.assertIs(trial.probe.d, d)
        self.assertNotEqual(trial.probe.READY, tr.n.READY)
        self.assertIn(trial.sealed().marker(trial.c.RESET), jobs[8].requires)
        self.assertEqual(trial.probe.ORDER, (tr.x.PARENT, tr.x.FIT, *d.ARMS))
        self.assertNotIn(d.MATCH, tr.n.ORDER)
